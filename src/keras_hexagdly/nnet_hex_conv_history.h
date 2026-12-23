#ifndef NNET_HEX_CONV_HISTORY_H_
#define NNET_HEX_CONV_HISTORY_H_

#include "ap_int.h"
#include "nnet_common.h"
#include "nnet_hex_conv_linebuffer.h"

// Conv3d of a continual model (keras_hexagdly.to_continual), io_parallel, one packet of frames per
// cycle: the depth stage with its history (hex_depth_stack_history) and the convolution that reads it
// (hex_conv_linebuffer), in one kernel.
//
// The two of them give the same values. But every value they exchange is then a variable of its own,
// depth_size * n_chan per pixel, and the memory and the time that Vitis HLS takes grow with the square
// of their number: more than 11 GB for one 5-frame filter on a 24x24 grid, not yet scheduled after 15 min.
// Here the frames of a pixel are one word, and on a large grid the output pixels go by blocks
// (hex_lb_blocks).
//
// config: the one of the convolution, whose n_chan channels are the depth_size frames of
// n_chan / depth_size channels, oldest first, and whose table indices[] counts the output frames one
// after the other.

namespace nnet {

// SIZE output pixels. taps: for each neighbor, the depth_size frames, the first value in the low bits.
template <typename CONFIG_T, unsigned SIZE, class data_T, class w_T, class b_T, class res_T>
void hex_conv_history_pixels(
    const ap_uint<CONFIG_T::n_chan * data_T::width> taps[SIZE][CONFIG_T::k],
    const w_T weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    const b_T bias[CONFIG_T::n_filt],
    res_T     res_out[SIZE][CONFIG_T::n_filt]
) {
    #pragma HLS INLINE
    constexpr unsigned BITS = data_T::width;
    for (unsigned i = 0; i < SIZE; i++) {
        #pragma HLS UNROLL
        data_T values[CONFIG_T::k * CONFIG_T::n_chan];
        #pragma HLS ARRAY_PARTITION variable=values complete
        for (unsigned ki = 0; ki < CONFIG_T::k; ki++) {
            #pragma HLS UNROLL
            for (unsigned c = 0; c < CONFIG_T::n_chan; c++) {
                #pragma HLS UNROLL
                values[ki * CONFIG_T::n_chan + c].range(BITS - 1, 0) =
                    taps[i][ki].range((c + 1) * BITS - 1, c * BITS);
            }
        }
        hex_lb_pixel_mac<CONFIG_T, data_T, w_T, b_T, res_T>(values, weights, bias, res_out[i]);
    }
}

// The same as a function of its own (hex_lb_blocks), or written out in the caller.
template <typename CONFIG_T, unsigned SIZE, class data_T, class w_T, class b_T, class res_T>
void hex_conv_history_block(
    const ap_uint<CONFIG_T::n_chan * data_T::width> taps[SIZE][CONFIG_T::k],
    const w_T weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    const b_T bias[CONFIG_T::n_filt],
    res_T     res_out[SIZE][CONFIG_T::n_filt],
    std::true_type
) {
    #pragma HLS INLINE off
    #pragma HLS PIPELINE II=1
    #pragma HLS ARRAY_PARTITION variable=taps complete dim=0
    #pragma HLS ARRAY_PARTITION variable=res_out complete dim=0
    hex_conv_history_pixels<CONFIG_T, SIZE, data_T, w_T, b_T, res_T>(taps, weights, bias, res_out);
}

template <typename CONFIG_T, unsigned SIZE, class data_T, class w_T, class b_T, class res_T>
void hex_conv_history_block(
    const ap_uint<CONFIG_T::n_chan * data_T::width> taps[SIZE][CONFIG_T::k],
    const w_T weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    const b_T bias[CONFIG_T::n_filt],
    res_T     res_out[SIZE][CONFIG_T::n_filt],
    std::false_type
) {
    #pragma HLS INLINE
    hex_conv_history_pixels<CONFIG_T, SIZE, data_T, w_T, b_T, res_T>(taps, weights, bias, res_out);
}

template <class data_T, class w_T, class b_T, class res_T, typename CONFIG_T>
void hex_conv_history(
    data_T input  [CONFIG_T::n_depth_in * CONFIG_T::in_height * CONFIG_T::in_width *
                   (CONFIG_T::n_chan / CONFIG_T::depth_size)],
    w_T    weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    b_T    bias   [CONFIG_T::n_filt],
    res_T  output [CONFIG_T::n_pixels * CONFIG_T::n_filt]
) {
    #pragma HLS PIPELINE II=1
    #pragma HLS ARRAY_PARTITION variable=weights complete
    #pragma HLS ARRAY_PARTITION variable=bias complete
    static_assert(CONFIG_T::n_partitions == 1 && CONFIG_T::reuse_factor == 1,
                  "hex_conv_history: every output pixel at once, in one cycle");
    constexpr unsigned N     = CONFIG_T::in_height * CONFIG_T::in_width;
    constexpr unsigned C     = CONFIG_T::n_chan / CONFIG_T::depth_size;
    constexpr unsigned BITS  = data_T::width;
    constexpr unsigned FRAME = C * BITS;                        // a pixel in one frame
    constexpr unsigned KEPT  = CONFIG_T::n_history * FRAME;     // in the frames of the history
    constexpr unsigned NEW   = CONFIG_T::n_depth_in * FRAME;    // in those of the packet
    constexpr unsigned TAP   = CONFIG_T::n_chan * BITS;         // in the depth_size frames of an output

    // The frames before this packet, oldest in the low bits; zero at the start, no reset (nnet_hex_depth.h).
    static ap_uint<KEPT> state[N];
    #pragma HLS ARRAY_PARTITION variable=state complete
    ap_uint<KEPT + NEW> column[N];
    #pragma HLS ARRAY_PARTITION variable=column complete
Column:
    for (unsigned p = 0; p < N; p++) {
        #pragma HLS UNROLL
        ap_uint<NEW> packet;
        for (unsigned i = 0; i < CONFIG_T::n_depth_in * C; i++) {
            #pragma HLS UNROLL
            packet.range((i + 1) * BITS - 1, i * BITS) =
                input[((i / C) * N + p) * C + i % C].range(BITS - 1, 0);
        }
        column[p].range(KEPT - 1, 0)          = state[p];
        column[p].range(KEPT + NEW - 1, KEPT) = packet;
        state[p] = column[p].range(KEPT + NEW - 1, NEW);
    }

    constexpr unsigned SIZE = hex_lb_blocks<CONFIG_T>::size, K = CONFIG_T::k, Cout = CONFIG_T::n_filt;
Block:
    for (unsigned b = 0; b < CONFIG_T::n_pixels / SIZE; b++) {
        #pragma HLS UNROLL
        ap_uint<TAP> taps[SIZE][K];
        #pragma HLS ARRAY_PARTITION variable=taps complete dim=0
        res_T result[SIZE][Cout];
        #pragma HLS ARRAY_PARTITION variable=result complete dim=0
        for (unsigned i = 0; i < SIZE * K; i++) {
            #pragma HLS UNROLL
            const int idx = CONFIG_T::indices[b * SIZE * K + i];
            if (idx >= 0) {
                const unsigned low = ((unsigned)idx / N) * CONFIG_T::depth_stride * FRAME;
                taps[i / K][i % K] = column[(unsigned)idx % N].range(low + TAP - 1, low);
            } else {
                taps[i / K][i % K] = 0;
            }
        }
        hex_conv_history_block<CONFIG_T, SIZE, data_T, w_T, b_T, res_T>(
            taps, weights, bias, result, std::integral_constant<bool, hex_lb_blocks<CONFIG_T>::value>());
        for (unsigned i = 0; i < SIZE * Cout; i++) {
            #pragma HLS UNROLL
            output[b * SIZE * Cout + i] = result[i / Cout][i % Cout];
        }
    }
}

} // namespace nnet

#endif // NNET_HEX_CONV_HISTORY_H_
