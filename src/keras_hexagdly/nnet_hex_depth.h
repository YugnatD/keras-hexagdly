#ifndef NNET_HEX_DEPTH_H_
#define NNET_HEX_DEPTH_H_

#include "nnet_common.h"
#include "nnet_helpers.h"
#include "nnet_hex_depth_stream.h" // hex_depth_config

// Depth stage of the 3D hexagonal layers, io_parallel. Same roles as the io_stream kernels
// (nnet_hex_depth_stream.h): output frame t is made of the input frames t*ds - pad_front + d,
// d = 0 .. depth_size-1, zero outside the volume. The whole volume is in registers here, so the
// stack is wiring only and the pooling one tree of comparators per output value: every loop is
// unrolled, one volume per cycle.

namespace nnet {

template <class data_T, class res_T, typename CONFIG_T>
void hex_depth_stack(
    data_T input [CONFIG_T::n_depth_in * CONFIG_T::n_pix * CONFIG_T::n_chan],
    res_T  output[CONFIG_T::n_depth_out * CONFIG_T::n_pix * CONFIG_T::depth_size * CONFIG_T::n_chan]
) {
    #pragma HLS PIPELINE II=1
    constexpr int C = (int)CONFIG_T::n_chan, N = (int)CONFIG_T::n_pix, DK = (int)CONFIG_T::depth_size;
    for (int t = 0; t < (int)CONFIG_T::n_depth_out; t++) {
        #pragma HLS UNROLL
        for (int d = 0; d < DK; d++) {
            #pragma HLS UNROLL
            const int frame = t * (int)CONFIG_T::depth_stride - (int)CONFIG_T::pad_front + d;
            const bool inside = frame >= 0 && frame < (int)CONFIG_T::n_depth_in;
            for (int p = 0; p < N; p++) {
                #pragma HLS UNROLL
                for (int c = 0; c < C; c++) {
                    #pragma HLS UNROLL
                    res_T value = 0;
                    if (inside) value = input[(frame * N + p) * C + c];
                    output[((t * N + p) * DK + d) * C + c] = value;
                }
            }
        }
    }
}

template <class data_T, class res_T, typename CONFIG_T>
void hex_depth_pool(
    data_T input [CONFIG_T::n_depth_in * CONFIG_T::n_pix * CONFIG_T::n_chan],
    res_T  output[CONFIG_T::n_depth_out * CONFIG_T::n_pix * CONFIG_T::n_chan]
) {
    #pragma HLS PIPELINE II=1
    static_assert(CONFIG_T::pad_front == 0, "hex_depth_pool: depth pooling is not padded");
    constexpr unsigned N = CONFIG_T::n_pix * CONFIG_T::n_chan;
    for (unsigned t = 0; t < CONFIG_T::n_depth_out; t++) {
        #pragma HLS UNROLL
        for (unsigned i = 0; i < N; i++) {
            #pragma HLS UNROLL
            data_T column[CONFIG_T::depth_size];
            #pragma HLS ARRAY_PARTITION variable=column complete
            for (unsigned d = 0; d < CONFIG_T::depth_size; d++) {
                #pragma HLS UNROLL
                column[d] = input[(t * CONFIG_T::depth_stride + d) * N + i];
            }
            nnet::Op_max<data_T> op_max;
            output[t * N + i] =
                (res_T)nnet::reduce<data_T, CONFIG_T::depth_size, nnet::Op_max<data_T>>(column, op_max);
        }
    }
}

// ---- Continual models (keras_hexagdly.to_continual) ----
//
// The input is one packet of n_depth_in frames of a stream, and the layer keeps the n_history frames
// before it from one call to the next: `state`, oldest frame first, zero at the start. A new packet
// is accepted every cycle, for as long as every loop is unrolled: the state is written in the cycle
// it is read. There is no reset: n_history frames later the state depends on the stream only.
//
// C simulation shares the state between calls as the hardware does, but says nothing about the
// schedule: check a change here with an RTL co-simulation over several events.

// The configuration of the depth stage once the history is in front of the packet.
template <typename CONFIG_T> struct hex_depth_with_history : CONFIG_T {
    static const unsigned n_depth_in = CONFIG_T::n_history + CONFIG_T::n_depth_in;
};

// volume = the history, then the packet; the last n_history frames of it are the next history.
template <class data_T, typename CONFIG_T>
void hex_history_step(
    data_T input [CONFIG_T::n_depth_in * CONFIG_T::n_pix * CONFIG_T::n_chan],
    data_T state [CONFIG_T::n_history * CONFIG_T::n_pix * CONFIG_T::n_chan],
    data_T volume[(CONFIG_T::n_history + CONFIG_T::n_depth_in) * CONFIG_T::n_pix * CONFIG_T::n_chan]
) {
    #pragma HLS INLINE
    constexpr unsigned KEPT = CONFIG_T::n_history * CONFIG_T::n_pix * CONFIG_T::n_chan;
    constexpr unsigned NEW  = CONFIG_T::n_depth_in * CONFIG_T::n_pix * CONFIG_T::n_chan;
Kept:
    for (unsigned i = 0; i < KEPT; i++) {
        #pragma HLS UNROLL
        volume[i] = state[i];
    }
New:
    for (unsigned i = 0; i < NEW; i++) {
        #pragma HLS UNROLL
        volume[KEPT + i] = input[i];
    }
Shift:
    for (unsigned i = 0; i < KEPT; i++) {
        #pragma HLS UNROLL
        state[i] = volume[NEW + i];
    }
}

#define HEX_HISTORY_VOLUME                                                                              \
    static data_T state[CONFIG_T::n_history * CONFIG_T::n_pix * CONFIG_T::n_chan];                      \
    data_T volume[(CONFIG_T::n_history + CONFIG_T::n_depth_in) * CONFIG_T::n_pix * CONFIG_T::n_chan];

// FrameHistory: the packet with the frames before it, for a layer that needs all of them.
template <class data_T, class res_T, typename CONFIG_T>
void hex_frame_history(
    data_T input [CONFIG_T::n_depth_in * CONFIG_T::n_pix * CONFIG_T::n_chan],
    res_T  output[(CONFIG_T::n_history + CONFIG_T::n_depth_in) * CONFIG_T::n_pix * CONFIG_T::n_chan]
) {
    #pragma HLS PIPELINE II=1
    HEX_HISTORY_VOLUME
    #pragma HLS ARRAY_PARTITION variable=state complete
    #pragma HLS ARRAY_PARTITION variable=volume complete
    hex_history_step<data_T, CONFIG_T>(input, state, volume);
    for (unsigned i = 0; i < (CONFIG_T::n_history + CONFIG_T::n_depth_in) * CONFIG_T::n_pix * CONFIG_T::n_chan; i++) {
        #pragma HLS UNROLL
        output[i] = volume[i];
    }
}

// Conv3d depth stage with its history: hex_depth_stack on the history and the packet.
template <class data_T, class res_T, typename CONFIG_T>
void hex_depth_stack_history(
    data_T input [CONFIG_T::n_depth_in * CONFIG_T::n_pix * CONFIG_T::n_chan],
    res_T  output[CONFIG_T::n_depth_out * CONFIG_T::n_pix * CONFIG_T::depth_size * CONFIG_T::n_chan]
) {
    #pragma HLS PIPELINE II=1
    HEX_HISTORY_VOLUME
    #pragma HLS ARRAY_PARTITION variable=state complete
    #pragma HLS ARRAY_PARTITION variable=volume complete
    hex_history_step<data_T, CONFIG_T>(input, state, volume);
    hex_depth_stack<data_T, res_T, hex_depth_with_history<CONFIG_T>>(volume, output);
}

// MaxPool3d depth stage with its history.
template <class data_T, class res_T, typename CONFIG_T>
void hex_depth_pool_history(
    data_T input [CONFIG_T::n_depth_in * CONFIG_T::n_pix * CONFIG_T::n_chan],
    res_T  output[CONFIG_T::n_depth_out * CONFIG_T::n_pix * CONFIG_T::n_chan]
) {
    #pragma HLS PIPELINE II=1
    HEX_HISTORY_VOLUME
    #pragma HLS ARRAY_PARTITION variable=state complete
    #pragma HLS ARRAY_PARTITION variable=volume complete
    hex_history_step<data_T, CONFIG_T>(input, state, volume);
    hex_depth_pool<data_T, res_T, hex_depth_with_history<CONFIG_T>>(volume, output);
}

#undef HEX_HISTORY_VOLUME

} // namespace nnet

#endif // NNET_HEX_DEPTH_H_
