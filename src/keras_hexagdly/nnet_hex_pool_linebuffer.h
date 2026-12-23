#ifndef NNET_HEX_POOL_LINEBUFFER_H_
#define NNET_HEX_POOL_LINEBUFFER_H_

#include "nnet_common.h"
#include "nnet_helpers.h"
#include "nnet_hex_conv_linebuffer.h" // hex_lb_emit_index, hex_lb_bits, hex_lb_gather

// Fused hexagonal neighbor max-pool for the "linebuffer" export strategy —
// io_parallel variant + the shared per-pixel max body reused by the io_stream
// line-buffer kernel (nnet_hex_pool_linebuffer_stream.h).
//
// Reduces the max over the K neighbor taps of each output pixel.  Border slots
// (indices == -1, or out-of-bounds in the stream window) contribute 0, matching
// hexagdly's zero-padded MaxPool border.  No weights.  Any hex stride: output
// pixel (oh, ow) maps to input base (stride*oh, stride*ow).
//
// Corresponds to the HexPoolLineBuffer Keras layer (hex_gather.py).

namespace nnet {

struct hex_pool_linebuffer_config {
    static const unsigned in_height  = 8;
    static const unsigned in_width   = 8;
    static const unsigned out_height = 8;
    static const unsigned out_width  = 8;
    static const unsigned stride     = 1;
    // Frames one after the other (see hex_conv_linebuffer_config).
    static const unsigned n_frames   = 1;
    static const int      dr_max     = 1;
    static const unsigned n_chan     = 1;   // channels pass through
    static const unsigned k          = 7;   // neighbor slots K
    static const unsigned rows_resident = 2;
    // Column extent of the tap footprint, max(dc)-min(dc)+1 over both parities;
    // used by the io_stream kernel to bank the row buffer's column axis.
    static const unsigned col_span      = 3;
    // Max tap column offset; the io_stream kernel emits an output pixel dc_max
    // input columns behind the read head so its register window already holds
    // every tap column (see nnet_hex_conv_linebuffer_stream.h).
    static const int      dc_max        = 1;

    static const unsigned reuse_factor = 1;

    // io_parallel only: output pixels per iteration, as for the convolution.
    static const unsigned n_pixels     = 1;
    static const unsigned n_partitions = 64;
    // io_parallel only: see hex_conv_linebuffer_config.
    static const bool     shift_window  = false;
    static const unsigned window_length = 1;
    static const int      window_min    = 0;

    static const int indices[n_frames * out_height * out_width * k];
    static const int off_even[k][2];
    static const int off_odd[k][2];
};

// Shared per-output-pixel max reduction over the K taps (border taps are 0).
template <typename CONFIG_T, class dval, class rval>
void hex_lb_pixel_max(
    const dval taps[CONFIG_T::k * CONFIG_T::n_chan],
    rval       res_out[CONFIG_T::n_chan]
) {
    #pragma HLS INLINE
    constexpr unsigned C = CONFIG_T::n_chan;
    for (unsigned c = 0; c < C; c++) {
        #pragma HLS UNROLL
        // Balanced tree (hls4ml's nnet::reduce), not a running max: a chain of k - 1
        // compare-selects is k - 1 levels deep, and since the window moves every cycle each tap
        // still waiting for its comparison is carried in pipeline registers -- registers that
        // grow as k^2 / 2 (0.7.1, k = 7, 16 channels of 24 bits: 16 657 FF for a 4 608-bit window).
        dval column[CONFIG_T::k];
        #pragma HLS ARRAY_PARTITION variable=column complete
        for (unsigned ki = 0; ki < CONFIG_T::k; ki++) {
            #pragma HLS UNROLL
            column[ki] = taps[ki * C + c];
        }
        nnet::Op_max<dval> op_max;
        res_out[c] = (rval)nnet::reduce<dval, CONFIG_T::k, nnet::Op_max<dval>>(column, op_max);
    }
}

// io_parallel: gather + max over the whole registered frame, n_pixels output pixels per cycle.
template <class data_T, class res_T, typename CONFIG_T>
void hex_pool_linebuffer(
    data_T input  [CONFIG_T::n_frames * CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    res_T  output [CONFIG_T::n_pixels * CONFIG_T::n_partitions * CONFIG_T::n_chan]
) {
    constexpr unsigned C = CONFIG_T::n_chan;
    static_assert(CONFIG_T::n_frames * CONFIG_T::out_height * CONFIG_T::out_width ==
                      CONFIG_T::n_pixels * CONFIG_T::n_partitions,
                  "hex_pool_linebuffer: n_pixels must divide the number of output pixels");

    data_T window[CONFIG_T::window_length * CONFIG_T::n_chan];  // hex_lb_gather
    #pragma HLS ARRAY_PARTITION variable=window complete
PartitionLoop:
    for (unsigned i_part = 0; i_part < CONFIG_T::n_partitions; i_part++) {
        #pragma HLS PIPELINE II=1
        data_T taps[CONFIG_T::n_pixels][CONFIG_T::k * C];
        #pragma HLS ARRAY_PARTITION variable=taps complete dim=0
        hex_lb_gather<CONFIG_T, data_T>(
            input, i_part, window, taps, std::integral_constant<bool, CONFIG_T::shift_window>());
        for (unsigned i_pxl = 0; i_pxl < CONFIG_T::n_pixels; i_pxl++) {
            #pragma HLS UNROLL
            res_T res_out[C];
            #pragma HLS ARRAY_PARTITION variable=res_out complete
            hex_lb_pixel_max<CONFIG_T, data_T, res_T>(taps[i_pxl], res_out);
            for (unsigned c = 0; c < C; c++) {
                #pragma HLS UNROLL
                output[(i_part * CONFIG_T::n_pixels + i_pxl) * C + c] = res_out[c];
            }
        }
    }
}

} // namespace nnet

#endif // NNET_HEX_POOL_LINEBUFFER_H_
