#ifndef NNET_HEX_CONV_LINEBUFFER_H_
#define NNET_HEX_CONV_LINEBUFFER_H_

#include "ap_int.h"
#include "nnet_common.h"
#include "nnet_helpers.h"
#include "nnet_mult.h"

#include <type_traits>

// Which output pixel, if any, the traversal emits at the iteration whose read head is
// rr = r - 1 - dr_max rows and ce = c - dc_max columns past it: (rr / S, ce / S) when both
// are multiples of the stride and inside the output grid. Shared by the conv and pool
// stream kernels.
//
// With a stride that is a power of two the division and the modulo are a shift and a mask.
// With any other stride (3...) Vitis built real dividers in the traversal loop: measured at
// stride 3 on a 9x9x2 window, a pipeline 39 stages deep with 4 DSP and 4972 FF; decoding
// rr == o*S against every output row o (compile-time constants) instead gives 5 stages,
// 0 DSP and 1020 FF, for the same values.
#ifndef NNET_HEX_LB_EMIT_INDEX_
#define NNET_HEX_LB_EMIT_INDEX_
namespace nnet {
template <typename CONFIG_T> bool hex_lb_emit_index(int rr, int ce, int &oh, int &ow) {
    #pragma HLS INLINE
    constexpr int S  = (int)CONFIG_T::stride;
    constexpr int OH = (int)CONFIG_T::out_height;
    constexpr int OW = (int)CONFIG_T::out_width;
    if ((S & (S - 1)) == 0) {
        oh = rr / S;
        ow = ce / S;
        return rr >= 0 && (rr % S) == 0 && oh < OH && ce >= 0 && (ce % S) == 0 && ow < OW;
    }
    bool row_hit = false, col_hit = false;
    oh = 0;
    ow = 0;
    for (int o = 0; o < OH; o++) {
        #pragma HLS UNROLL
        if (rr == o * S) {
            row_hit = true;
            oh = o;
        }
    }
    for (int o = 0; o < OW; o++) {
        #pragma HLS UNROLL
        if (ce == o * S) {
            col_hit = true;
            ow = o;
        }
    }
    return row_hit && col_hit;
}

// Bits needed to count from 0 to n - 1 (at least 1).
constexpr int hex_lb_bits(unsigned n) { return n <= 2 ? 1 : 1 + hex_lb_bits((n + 1) / 2); }
} // namespace nnet
#endif

// Fused hexagonal gather + ring-MAC for the keras-hexagdly "linebuffer" export
// strategy — io_parallel variant (and the shared per-pixel MAC body reused by
// the io_stream line-buffer kernel in nnet_hex_conv_linebuffer_stream.h).
//
// In io_parallel the whole frame is in registers: for each output pixel, the kernel reads the K
// neighbor taps from it through the compile-time indices[] table (-1 = border -> zero) and applies
// the ring-shared MAC. n_pixels output pixels (ParallelizationFactor) are computed per iteration,
// and reuse_factor cycles are spent on each iteration. The line buffer, hence the memory saving,
// only exists in io_stream.
//
// Corresponds to the HexConvLineBuffer Keras layer (hex_gather.py).

namespace nnet {

struct hex_conv_linebuffer_config {
    static const unsigned in_height  = 8;  // H_in
    static const unsigned in_width   = 8;  // W_in
    static const unsigned out_height = 8;  // H_out (N_out = out_height*out_width)
    static const unsigned out_width  = 8;  // W_out
    static const unsigned stride     = 1;  // hex stride: input base = stride*output pos
    // io_stream only: number of (H, W) frames streamed back to back through the
    // kernel. 1 for a 2D layer. A 3D layer is a depth stage (nnet_hex_depth_stream.h)
    // followed by this kernel run over its n_frames output frames: the line buffer
    // and the window are simply traversed n_frames times, each frame with its own
    // zero border (virtual rows and columns flush the previous frame out).
    static const unsigned n_frames   = 1;
    static const int      dr_max     = 1;  // max tap row offset (emit-timing threshold)
    static const unsigned n_chan    = 1;   // Cin
    static const unsigned n_filt    = 4;   // Cout
    static const unsigned k         = 7;   // neighbor slots K
    static const unsigned num_weight_rows = 7;  // K (full) or num_rings (shared)
    static const unsigned rows_resident   = 2;  // dr_max - dr_min (== 2*kernel_size)
    // Column extent of the tap footprint, max(dc)-min(dc)+1 over both parities.
    // Used by the io_stream kernel to bank the row buffer's column axis so the
    // K taps of one output pixel never collide on the same memory port.
    static const unsigned col_span        = 3;
    // Max tap column offset. With col_span this pins the tap footprint's column
    // extent [dc_min, dc_max]; the io_stream kernel needs dc_max on its own to
    // place the emit column lag (see that file).
    static const int      dc_max          = 1;

    // Parallelization (parallel variant only): n_pixels output pixels per
    // partition-loop iteration; partition loop pipelines at II=reuse_factor.
    static const unsigned n_pixels     = 1;
    static const unsigned n_partitions = 64;
    // io_parallel: fold the products over reuse_factor cycles explicitly (reuse_factor > 1 in the
    // dataflow style of hls4ml; the pipeline style unrolls every loop, folding included).
    static const bool folded = false;
    // io_parallel: read the taps from a window of registers that shifts by n_pixels input pixels per
    // partition (hex_lb_gather, stride 1). window_min: input pixel at window position 0 for the first
    // partition. For each tap of a partition: the one or two window positions it is read at, and
    // for each partition, which one (0: border -> zero).
    static const bool     shift_window  = false;
    static const unsigned window_length = 1;
    static const int      window_min    = 0;
    static const unsigned reuse_factor = 1;
    // hex_conv_history only (nnet_hex_conv_history.h): the frames kept, those of a packet, and the depth
    // window of the Conv3d. n_chan is then depth_size times the channels of a frame.
    static const unsigned n_history    = 0;
    static const unsigned n_depth_in   = 1;
    static const unsigned depth_size   = 1;
    static const unsigned depth_stride = 1;
    static const unsigned multiplier_limit =
        DIV_ROUNDUP(n_pixels * num_weight_rows * n_chan * n_filt, reuse_factor);

    // Compute strategy (nnet::latency | nnet::resource), mirroring hls4ml's own
    // conv_2d_buffer_cl. In io_stream it decides whether the per-pixel loop is
    // pipelined (latency: one pixel per reuse_factor cycles) or left unpipelined
    // with a single time-shared emit instance whose MAC is reuse-folded
    // (resource). Ignored by the io_parallel kernel below.
    static const unsigned strategy = nnet::latency;

    // io_stream only: run the line buffer and the MAC as two concurrent dataflow
    // processes (hex_conv_linebuffer_stream_dataflow) instead of one fused loop.
    // Set per layer by the handler from the hls4ml config key "Dataflow".
    static const bool dataflow = false;

    // Slot -> weight row map (ring index when sharing, identity otherwise).
    static const unsigned row_map[k];
    // Flat neighbor index table (N_out*K), -1 = border -> zero (parallel gather).
    static const int indices[n_frames * out_height * out_width * k];
    // Per-parity tap offsets (dr, dc) relative to the output pixel (stream
    // line-buffer variant); off_even for even output columns, off_odd for odd.
    static const int off_even[k][2];
    static const int off_odd[k][2];

    typedef float weight_t;
    typedef float bias_t;
    typedef float accum_t;
    // Type of a tap and of a ring sum of taps, as they enter the product: the
    // input type widened by ceil(log2(largest ring)) integer bits (the handler
    // emits it). It is NOT accum_t: the accumulator is sized for the sum of the
    // products w*x, which says nothing about x. With small weights it can be
    // narrower than the data, and a tap cast into it wrapped before it was
    // multiplied -- a wrong result, where a wrap of the accumulation itself
    // cancels out (modular arithmetic) as long as the final sum fits.
    typedef float ringsum_t;

    // Product kernel, selected by the handler from the data/weight precisions
    // exactly as hls4ml does for its own layers (nnet::product::mult for plain
    // fixed-point, but weight_binary / weight_ternary / weight_exponential when
    // the weights are quantized -- for exponential weights a plain `a * w` would
    // be numerically WRONG, since that product is a shift, not a multiply).
    // Ring sharing stays valid for all of them: every supported product is
    // distributive, so w*(x_a + x_b) == w*x_a + w*x_b still holds.
    template <class x_T, class y_T> using product = nnet::product::mult<x_T, y_T>;

    // The weights are ports, and hold 0 or +-2^e only: hex_lb_shift_sums.
    static const bool shift_weights = false;
};

constexpr unsigned hex_lb_clog2(unsigned n) { return n <= 1 ? 0 : 1 + hex_lb_clog2((n + 1) / 2); }

template <class T> struct hex_lb_signed;
template <int W, int I, ap_q_mode Q, ap_o_mode O, int N> struct hex_lb_signed<ap_fixed<W, I, Q, O, N>> {
    static const bool value = true;
};
template <int W, int I, ap_q_mode Q, ap_o_mode O, int N> struct hex_lb_signed<ap_ufixed<W, I, Q, O, N>> {
    static const bool value = false;
};

// The sums of hex_lb_pixel_mac for weights that are read from ports and are 0 or +-2^e (in w_T, a signed
// ap_fixed whose lowest bit is the smallest power): a shifter for each product, no multiplier.
//
// No product is negated. With ~x = -x - 1, a weight -2^e gives -x * 2^e = ~x * 2^e + 2^e: the inverter goes
// in front of the shifter, and the 2^e of the negative weights are one sum per filter, the same for every pixel.
template <typename CONFIG_T, class ring_T, class w_T, class b_T, class rval>
void hex_lb_shift_sums(
    const ring_T ring_sum[CONFIG_T::num_weight_rows * CONFIG_T::n_chan],
    const w_T    weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    const b_T    bias[CONFIG_T::n_filt],
    rval         res_out[CONFIG_T::n_filt]
) {
    #pragma HLS INLINE
    constexpr unsigned N_IN = CONFIG_T::num_weight_rows * CONFIG_T::n_chan, Cout = CONFIG_T::n_filt;
    constexpr unsigned W = w_T::width, E = hex_lb_clog2(W), X = ring_T::width + 1;  // with a sign bit
    constexpr unsigned S = X + W + hex_lb_clog2(N_IN) + 1;
    // in units of (lowest bit of ring_T) * (lowest bit of w_T)
    typedef ap_fixed<S, S - (ring_T::width - ring_T::iwidth) - (w_T::width - w_T::iwidth)> sum_T;
    typedef typename CONFIG_T::accum_t acc_T;
Filter:
    for (unsigned o = 0; o < Cout; o++) {
        #pragma HLS UNROLL
        ap_int<S> sum = 0;
        ap_uint<S> negated = 0;
    Shift:
        for (unsigned i = 0; i < N_IN; i++) {
            #pragma HLS UNROLL
            ap_uint<W> w;
            w.range(W - 1, 0) = weights[i * Cout + o].range(W - 1, 0);
            const bool minus = w[W - 1];
            // 2^j is a single 1 in bit j, -2^j is 1 from bit j up: bit j is set and bit j - 1 is not
            ap_uint<E> e = 0;
            for (unsigned j = 1; j < W; j++) {
                #pragma HLS UNROLL
                if (w[j] && !w[j - 1]) e |= ap_uint<E>(j);
            }
            ap_uint<ring_T::width> bits;
            bits.range(ring_T::width - 1, 0) = ring_sum[i].range(ring_T::width - 1, 0);
            ap_int<X> x = bits;
            if (hex_lb_signed<ring_T>::value) x[X - 1] = bits[ring_T::width - 1];
            if (minus) x = ~x;
            if (w == 0) x = 0;
            sum += ap_int<X + W>(x) << e;
            if (minus) negated += ap_uint<W>(1) << e;
        }
        sum_T total;
        total.range(S - 1, 0) = ap_int<S>(sum + ap_int<S>(negated)).range(S - 1, 0);
        const acc_T acc = (acc_T)total + (acc_T)bias[o];
        res_out[o] = (rval)acc;
    }
}
// Only compiled for the layers that use it: the types of the others may have no bits to read.
template <bool SHIFT> struct hex_lb_shift {
    template <typename CONFIG_T, class ring_T, class w_T, class b_T, class rval>
    static void sums(const ring_T *, const w_T *, const b_T *, rval *) {
        #pragma HLS INLINE
    }
};
template <> struct hex_lb_shift<true> {
    template <typename CONFIG_T, class ring_T, class w_T, class b_T, class rval>
    static void sums(const ring_T *ring_sum, const w_T *weights, const b_T *bias, rval *res_out) {
        #pragma HLS INLINE
        hex_lb_shift_sums<CONFIG_T, ring_T, w_T, b_T, rval>(ring_sum, weights, bias, res_out);
    }
};

// -----------------------------------------------------------------------------
// Shared per-output-pixel ring-MAC body (adds-then-scale ring sharing).
//
// Arithmetic: fold the K taps into
// num_weight_rows ring sums (row_map is compile-time), one multiply per
// (ring, Cin, Cout), balanced accum into acc seeded with bias. w*(x_a+x_b) ==
// w*x_a + w*x_b holds exactly because the ring sum forms without loss in
// ringsum_t (the input type plus the bits of the sum) and the product is taken
// at full precision; only the product is cast into accum_t.
// -----------------------------------------------------------------------------
template <typename CONFIG_T, class dval, class w_T, class b_T, class rval>
void hex_lb_pixel_mac(
    const dval taps[CONFIG_T::k * CONFIG_T::n_chan],
    const w_T  weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    const b_T  bias[CONFIG_T::n_filt],
    rval       res_out[CONFIG_T::n_filt]
) {
    #pragma HLS INLINE
    typedef typename CONFIG_T::accum_t acc_T;
    typedef typename CONFIG_T::ringsum_t ring_T;  // taps and ring sums: see ringsum_t
    constexpr unsigned n_rows = CONFIG_T::num_weight_rows;
    constexpr unsigned Cin    = CONFIG_T::n_chan;
    constexpr unsigned Cout   = CONFIG_T::n_filt;

    ring_T ring_sum[n_rows * Cin];
    #pragma HLS ARRAY_PARTITION variable=ring_sum complete
RingReset:
    for (unsigned rc = 0; rc < n_rows * Cin; rc++) {
        #pragma HLS UNROLL
        ring_sum[rc] = (ring_T)0;
    }
RingSumK:
    for (unsigned ki = 0; ki < CONFIG_T::k; ki++) {
        #pragma HLS UNROLL
        const unsigned row = CONFIG_T::row_map[ki];
        for (unsigned c = 0; c < Cin; c++) {
            #pragma HLS UNROLL
            ring_sum[row * Cin + c] += (ring_T)taps[ki * Cin + c];
        }
    }

    if (CONFIG_T::shift_weights) {
        hex_lb_shift<CONFIG_T::shift_weights>::template sums<CONFIG_T, ring_T, w_T, b_T, rval>(
            ring_sum, weights, bias, res_out);
        return;
    }
    acc_T acc[Cout];
    #pragma HLS ARRAY_PARTITION variable=acc complete
    for (unsigned o = 0; o < Cout; o++) {
        #pragma HLS UNROLL
        acc[o] = (acc_T)bias[o];
    }
Product:
    for (unsigned row = 0; row < n_rows; row++) {
        #pragma HLS UNROLL
        for (unsigned c = 0; c < Cin; c++) {
            #pragma HLS UNROLL
            const ring_T s = ring_sum[row * Cin + c];
            for (unsigned o = 0; o < Cout; o++) {
                #pragma HLS UNROLL
                acc[o] += (acc_T)CONFIG_T::template product<ring_T, w_T>::product(
                    s, weights[(row * Cin + c) * Cout + o]);
            }
        }
    }
    for (unsigned o = 0; o < Cout; o++) {
        #pragma HLS UNROLL
        res_out[o] = (rval)acc[o];
    }
}

// A whole frame computed at once, in one cycle: the output pixels go by blocks, and a block is a function
// that Vitis HLS compiles once and repeats. For a 24x24 frame, the products written out for every pixel are
// a million instructions, 9 minutes in the first phase of the synthesis; a function per pixel is 576 calls,
// on which a later phase spent more than 10. On a small frame they are better written out, since HLS
// then removes the products of the border, which has fewer neighbors (596 DSP instead of 740 for a small
// network on a 6x4 grid, although with 9% more LUT).
constexpr unsigned hex_lb_divisor(unsigned n, unsigned most) { // the largest divisor of n up to `most`
    return most <= 1 ? 1 : n % most == 0 ? most : hex_lb_divisor(n, most - 1);
}
template <typename CONFIG_T> struct hex_lb_blocks {
    static const unsigned per_pixel =
        CONFIG_T::n_chan * (CONFIG_T::k + CONFIG_T::num_weight_rows * CONFIG_T::n_filt);
    static const bool value = CONFIG_T::n_partitions == 1 && CONFIG_T::reuse_factor == 1 &&
                              CONFIG_T::n_pixels * per_pixel > 4096;
    static const unsigned size =  // pixels in a block
        hex_lb_divisor(CONFIG_T::n_pixels, per_pixel >= 64 ? 2048 / per_pixel : 32);
};

template <typename CONFIG_T, unsigned SIZE, class dval, class w_T, class b_T, class rval>
void hex_lb_block_mac(
    const dval taps[SIZE][CONFIG_T::k * CONFIG_T::n_chan],
    const w_T  weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    const b_T  bias[CONFIG_T::n_filt],
    rval       res_out[SIZE][CONFIG_T::n_filt]
) {
    #pragma HLS INLINE off
    #pragma HLS PIPELINE II=1
    #pragma HLS ARRAY_PARTITION variable=taps complete dim=0
    #pragma HLS ARRAY_PARTITION variable=res_out complete dim=0
    for (unsigned i = 0; i < SIZE; i++) {
        #pragma HLS UNROLL
        hex_lb_pixel_mac<CONFIG_T, dval, w_T, b_T, rval>(taps[i], weights, bias, res_out[i]);
    }
}

// -----------------------------------------------------------------------------
// Same per-output-pixel result as hex_lb_pixel_mac above, but the product stage
// is folded over reuse_factor cycles instead of being unrolled all at once.
//
// Why this exists (io_stream only): hex_lb_pixel_mac unrolls ALL
// num_weight_rows*n_chan*n_filt products unconditionally, so reuse_factor only
// changed the caller's pipeline II and never reduced the amount of logic the
// scheduler had to place. Past a few thousand unrolled products Vitis's
// scheduler stalls for hours (measured: a 19*16*32 = 9728-product layer never
// finished scheduling). Here the products are split across reuse_factor
// iterations, so only ceil(n_in/RF)*n_filt of them exist in hardware.
//
// Note we deliberately do NOT call nnet::dense_resource here even though the
// shape is a plain matmul: hls4ml's two dense kernels disagree on weight
// layout -- dense_latency indexes weights[in*n_out + out] while
// dense_resource indexes weights[out*n_in + in] (verified directly: same
// weights, same input, different results). Our weights are emitted in the
// former layout, so delegating would have silently transposed the kernel in
// resource mode. Owning this loop keeps the layout assumption in one place.
//
// Bit-exactness vs hex_lb_pixel_mac: identical products, identical bias
// seeding, identical output cast. Only the accumulation ORDER differs, which is
// immaterial in fixed point given the headroom accum_t is already sized for.
// -----------------------------------------------------------------------------
template <typename CONFIG_T, class dval, class w_T, class b_T, class rval>
void hex_lb_pixel_mac_reuse(
    const dval taps[CONFIG_T::k * CONFIG_T::n_chan],
    const w_T  weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    const b_T  bias[CONFIG_T::n_filt],
    rval       res_out[CONFIG_T::n_filt]
) {
    typedef typename CONFIG_T::accum_t acc_T;
    typedef typename CONFIG_T::ringsum_t ring_T;  // taps and ring sums: see ringsum_t
    constexpr unsigned n_rows = CONFIG_T::num_weight_rows;
    constexpr unsigned Cin    = CONFIG_T::n_chan;
    constexpr unsigned Cout   = CONFIG_T::n_filt;
    constexpr unsigned N_IN   = n_rows * Cin;              // ring sums feeding the matmul
    constexpr unsigned RF     = CONFIG_T::reuse_factor;
    constexpr unsigned IN_PER = DIV_ROUNDUP(N_IN, RF);     // ring sums handled per cycle

    // Ring fold: K taps -> num_weight_rows ring sums (identity when weights are
    // not shared, in which case num_weight_rows == k and this is just a rename).
    ring_T ring_sum[N_IN];
    #pragma HLS ARRAY_PARTITION variable=ring_sum complete
RingReset:
    for (unsigned rc = 0; rc < N_IN; rc++) {
        #pragma HLS UNROLL
        ring_sum[rc] = (ring_T)0;
    }
RingSumK:
    for (unsigned ki = 0; ki < CONFIG_T::k; ki++) {
        #pragma HLS UNROLL
        const unsigned row = CONFIG_T::row_map[ki];
        for (unsigned c = 0; c < Cin; c++) {
            #pragma HLS UNROLL
            ring_sum[row * Cin + c] += (ring_T)taps[ki * Cin + c];
        }
    }

    acc_T acc[Cout];
    #pragma HLS ARRAY_PARTITION variable=acc complete
InitAccum:
    for (unsigned o = 0; o < Cout; o++) {
        #pragma HLS UNROLL
        acc[o] = (acc_T)bias[o];
    }

    // Iteration ir consumes ring sums [ir*IN_PER, (ir+1)*IN_PER) against the
    // CONTIGUOUS slice [ir*MAC_BLOCK, (ir+1)*MAC_BLOCK) of the weight array
    // (MAC_BLOCK = IN_PER*Cout), i.e. MAC_BLOCK parallel scalar reads. The
    // caller leaves `weights` unconstrained and lets Vitis split it into small
    // distributed ROMs, which costs 0 BRAM as long as MAC_BLOCK stays modest --
    // see the measured sweep in nnet_hex_conv_linebuffer_stream.h before adding
    // any ARRAY_RESHAPE here. If this loop is ever reordered to a strided index
    // (nnet_dense_resource's ir + j*RF), that analysis has to be redone: the
    // access pattern is what decides which reshape mode, if any, applies.
ReuseLoop:
    for (unsigned ir = 0; ir < RF; ir++) {
        // rewind: the loop restarts on the next output pixel without draining,
        // which Vitis confirms it applies here ("Rewinding loop 'ReuseLoop'").
        // Measured on a 19x16x32 layer at RF=64: Fmax 75 -> 130 MHz and wall
        // clock 254 -> 145 us, for +6% FF and +5% LUT of the device. Note this
        // is the same mechanism behind the HLS 200-656 "auto-rewind pipeline"
        // dataflow warning documented in the stream kernel; it is verified by
        // cosim there, but treat it as suspect if a deadlock ever reappears.
        #pragma HLS PIPELINE II=1 rewind
        // The products of this iteration are summed on their own, then added to
        // acc once: the loop-carried path is a single adder. Adding each product
        // straight into acc left, when RF does not divide N_IN, a chain of adders
        // and selects (the in_idx guard) on that path, which missed timing.
        acc_T part[Cout];
        #pragma HLS ARRAY_PARTITION variable=part complete
        for (unsigned o = 0; o < Cout; o++) {
            #pragma HLS UNROLL
            part[o] = (acc_T)0;
        }
    MultLoop:
        for (unsigned j = 0; j < IN_PER; j++) {
            #pragma HLS UNROLL
            const unsigned in_idx = ir * IN_PER + j;
            if (in_idx < N_IN) {  // only bites when RF does not divide N_IN
                const ring_T s = ring_sum[in_idx];
                for (unsigned o = 0; o < Cout; o++) {
                    #pragma HLS UNROLL
                    part[o] += (acc_T)CONFIG_T::template product<ring_T, w_T>::product(
                        s, weights[in_idx * Cout + o]);
                }
            }
        }
        for (unsigned o = 0; o < Cout; o++) {
            #pragma HLS UNROLL
            acc[o] += part[o];
        }
    }

    for (unsigned o = 0; o < Cout; o++) {
        #pragma HLS UNROLL
        res_out[o] = (rval)acc[o];
    }
}

// Ring fold of the taps of one pixel: K taps -> num_weight_rows sums per input channel (a rename
// without weight sharing). Same operations as the head of hex_lb_pixel_mac_reuse.
template <typename CONFIG_T, class dval>
void hex_lb_ring_sums(
    const dval t[CONFIG_T::k * CONFIG_T::n_chan],
    typename CONFIG_T::ringsum_t ring_sum[CONFIG_T::num_weight_rows * CONFIG_T::n_chan]
) {
    #pragma HLS INLINE
    typedef typename CONFIG_T::ringsum_t ring_T;
    constexpr unsigned Cin  = CONFIG_T::n_chan;
    constexpr unsigned N_IN = CONFIG_T::num_weight_rows * Cin;
    ring_T rs[N_IN];
    #pragma HLS ARRAY_PARTITION variable=rs complete
    for (unsigned rc = 0; rc < N_IN; rc++) {
        #pragma HLS UNROLL
        rs[rc] = (ring_T)0;
    }
    for (unsigned ki = 0; ki < CONFIG_T::k; ki++) {
        #pragma HLS UNROLL
        const unsigned row = CONFIG_T::row_map[ki];
        for (unsigned c = 0; c < Cin; c++) {
            #pragma HLS UNROLL
            rs[row * Cin + c] += (ring_T)t[ki * Cin + c];
        }
    }
    for (unsigned rc = 0; rc < N_IN; rc++) {
        #pragma HLS UNROLL
        ring_sum[rc] = rs[rc];
    }
}

// MAC iteration ir of one pixel, for the folded loops: block ir of the ring sums times its slice of
// the weights, added to the accumulators (which start from the bias at ir == 0). `res` receives
// the accumulators cast to the output type; it is the pixel once ir == reuse_factor - 1. Same
// operations, in the same order, as one iteration of the ReuseLoop of hex_lb_pixel_mac_reuse.
template <class w_T, class b_T, class rval, typename CONFIG_T, class out_T>
void hex_lb_mac_block(
    unsigned ir,
    const typename CONFIG_T::ringsum_t ring_sum[CONFIG_T::num_weight_rows * CONFIG_T::n_chan],
    w_T weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    b_T bias[CONFIG_T::n_filt],
    typename CONFIG_T::accum_t acc[CONFIG_T::n_filt],
    out_T &res
) {
    #pragma HLS INLINE
    typedef typename CONFIG_T::accum_t acc_T;
    typedef typename CONFIG_T::ringsum_t ring_T;
    constexpr unsigned Cout   = CONFIG_T::n_filt;
    constexpr unsigned N_IN   = CONFIG_T::num_weight_rows * CONFIG_T::n_chan;
    constexpr unsigned IN_PER = DIV_ROUNDUP(N_IN, CONFIG_T::reuse_factor);
    // The products of this iteration are summed on their own, then added to acc once: the
    // loop-carried path is a single adder.
    acc_T part[Cout];
    #pragma HLS ARRAY_PARTITION variable=part complete
    for (unsigned o = 0; o < Cout; o++) {
        #pragma HLS UNROLL
        part[o] = (acc_T)0;
    }
    // The inputs and weights of iteration ir are read at the index ir * IN_PER + j, as in the
    // ReuseLoop of hex_lb_pixel_mac_reuse. Do NOT replace this by an explicit reuse_factor:1
    // selection over constant indices (`if (ir == r) w = weights[r * IN_PER + j ...]`): that form
    // passed every C-simulation test and gave a WRONG RTL (constant outputs) in co-simulation
    // with Vitis HLS 2024.2 (tests/smoke_cosim_dataflow.py --reuse 4,8), while this one passes.
    for (unsigned j = 0; j < IN_PER; j++) {
        #pragma HLS UNROLL
        const unsigned in_idx = ir * IN_PER + j;
        if (in_idx < N_IN) {  // only bites when RF does not divide N_IN
            const ring_T s = ring_sum[in_idx];
            for (unsigned o = 0; o < Cout; o++) {
                #pragma HLS UNROLL
                part[o] += (acc_T)CONFIG_T::template product<ring_T, w_T>::product(
                    s, weights[in_idx * Cout + o]);
            }
        }
    }
    for (unsigned o = 0; o < Cout; o++) {
        #pragma HLS UNROLL
        const acc_T base = (ir == 0) ? (acc_T)bias[o] : acc[o];
        acc[o] = base + part[o];
        res[o] = (rval)acc[o];
    }
}

// -----------------------------------------------------------------------------
// io_parallel: gather + MAC over the whole registered frame.
// -----------------------------------------------------------------------------

// The taps of the n_pixels output pixels of partition i_part, read through the table indices[]
// (-1 = border -> zero).
//
// Each tap is selected among the n_partitions positions it can come from, wired first, and not read
// at an address looked up in the table: `input` is a register array, and a variable address builds
// a multiplexer over ALL its elements for every tap, whatever the number of partitions.
template <typename CONFIG_T, class data_T>
void hex_lb_gather_partition(
    const data_T input[CONFIG_T::n_frames * CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    unsigned i_part,
    data_T taps[CONFIG_T::n_pixels][CONFIG_T::k * CONFIG_T::n_chan]
) {
    #pragma HLS INLINE
    constexpr unsigned Cin = CONFIG_T::n_chan;
Pixel:
    for (unsigned i_pxl = 0; i_pxl < CONFIG_T::n_pixels; i_pxl++) {
        #pragma HLS UNROLL
        for (unsigned ki = 0; ki < CONFIG_T::k; ki++) {
            #pragma HLS UNROLL
            for (unsigned c = 0; c < Cin; c++) {
                #pragma HLS UNROLL
                data_T positions[CONFIG_T::n_partitions];
                #pragma HLS ARRAY_PARTITION variable=positions complete
                for (unsigned p = 0; p < CONFIG_T::n_partitions; p++) {
                    #pragma HLS UNROLL
                    const int idx = CONFIG_T::indices[(p * CONFIG_T::n_pixels + i_pxl) * CONFIG_T::k + ki];
                    if (idx >= 0) {
                        positions[p] = input[(unsigned)idx * Cin + c];
                    } else {
                        positions[p] = 0;
                    }
                }
                taps[i_pxl][ki * Cin + c] = positions[i_part];
            }
        }
    }
}

// Same taps, from a window of registers instead of one multiplexer per tap.
//
// The output pixels are computed in raster order. With stride 1 the input pixels that a partition
// reads are those of the previous one, n_pixels further: the window holds all of them (from the
// first row of the footprint to the last), shifts by n_pixels per partition, and only its last n_pixels
// positions are read from the frame. One multiplexer over the partitions per new pixel, whatever the
// size of the kernel, where hex_lb_gather_partition has one per tap (7 or 19 times more). The first
// partition loads the whole window, so this costs no cycle. A tap moves between two positions at
// most, one per parity of the output column.
template <typename CONFIG_T, class data_T>
void hex_lb_gather(
    const data_T input[CONFIG_T::n_frames * CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    unsigned i_part,
    data_T window[CONFIG_T::window_length * CONFIG_T::n_chan],
    data_T taps[CONFIG_T::n_pixels][CONFIG_T::k * CONFIG_T::n_chan],
    std::true_type  // shift_window
) {
    #pragma HLS INLINE
    constexpr int Cin  = (int)CONFIG_T::n_chan;
    constexpr int LEN  = (int)CONFIG_T::window_length;
    constexpr int STEP = (int)CONFIG_T::n_pixels;
    constexpr int N_IN = (int)(CONFIG_T::n_frames * CONFIG_T::in_height * CONFIG_T::in_width);
    data_T moved[LEN * Cin];
    #pragma HLS ARRAY_PARTITION variable=moved complete
    for (int w = 0; w < LEN; w++) {
        #pragma HLS UNROLL
        for (int c = 0; c < Cin; c++) {
            #pragma HLS UNROLL
            if (w + STEP < LEN) {
                const int first = CONFIG_T::window_min + w;
                data_T loaded = 0;
                if (first >= 0 && first < N_IN) loaded = input[first * Cin + c];
                moved[w * Cin + c] = (i_part == 0) ? loaded : window[(w + STEP) * Cin + c];
            } else {
                data_T positions[CONFIG_T::n_partitions];
                #pragma HLS ARRAY_PARTITION variable=positions complete
                for (int p = 0; p < (int)CONFIG_T::n_partitions; p++) {
                    #pragma HLS UNROLL
                    const int idx = p * STEP + CONFIG_T::window_min + w;
                    if (idx >= 0 && idx < N_IN) {
                        positions[p] = input[idx * Cin + c];
                    } else {
                        positions[p] = 0;
                    }
                }
                moved[w * Cin + c] = positions[i_part];
            }
        }
    }
    for (int i = 0; i < LEN * Cin; i++) {
        #pragma HLS UNROLL
        window[i] = moved[i];
    }
    for (int i_pxl = 0; i_pxl < STEP; i_pxl++) {
        #pragma HLS UNROLL
        for (int ki = 0; ki < (int)CONFIG_T::k; ki++) {
            #pragma HLS UNROLL
            constexpr int K = (int)CONFIG_T::k;
            ap_uint<2> selections[CONFIG_T::n_partitions];
            #pragma HLS ARRAY_PARTITION variable=selections complete
            for (int p = 0; p < (int)CONFIG_T::n_partitions; p++) {
                #pragma HLS UNROLL
                selections[p] = CONFIG_T::tap_select[(p * STEP + i_pxl) * K + ki];
            }
            const ap_uint<2> selection = selections[i_part];
            for (int c = 0; c < Cin; c++) {
                #pragma HLS UNROLL
                const data_T a = moved[CONFIG_T::tap_position[i_pxl * K + ki][0] * Cin + c];
                const data_T b = moved[CONFIG_T::tap_position[i_pxl * K + ki][1] * Cin + c];
                data_T tap = 0;
                if (selection == 1) {
                    tap = a;
                } else if (selection == 2) {
                    tap = b;
                }
                taps[i_pxl][ki * Cin + c] = tap;
            }
        }
    }
}

template <typename CONFIG_T, class data_T>
void hex_lb_gather(
    const data_T input[CONFIG_T::n_frames * CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    unsigned i_part,
    data_T window[CONFIG_T::window_length * CONFIG_T::n_chan],
    data_T taps[CONFIG_T::n_pixels][CONFIG_T::k * CONFIG_T::n_chan],
    std::false_type  // shift_window
) {
    #pragma HLS INLINE
    hex_lb_gather_partition<CONFIG_T, data_T>(input, i_part, taps);
}

// Every product of a partition in the same cycle: reuse_factor 1, or the `pipeline` style of
// hls4ml, whose top-level PIPELINE unrolls every loop (reuse_factor is then the initiation
// interval of the whole model, and the multiplier limit is what shares the products).
template <class data_T, class w_T, class b_T, class res_T, typename CONFIG_T>
void hex_conv_linebuffer_impl(
    data_T input  [CONFIG_T::n_frames * CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    w_T    weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    b_T    bias   [CONFIG_T::n_filt],
    res_T  output [CONFIG_T::n_pixels * CONFIG_T::n_partitions * CONFIG_T::n_filt],
    std::integral_constant<int, 0>
) {
    #pragma HLS INLINE
    constexpr unsigned Cin  = CONFIG_T::n_chan;
    constexpr unsigned Cout = CONFIG_T::n_filt;
    #pragma HLS ARRAY_PARTITION variable=weights complete
    #pragma HLS ALLOCATION operation instances=mul limit=CONFIG_T::multiplier_limit

    data_T window[CONFIG_T::window_length * CONFIG_T::n_chan];  // hex_lb_gather
    #pragma HLS ARRAY_PARTITION variable=window complete
    // With the shifting window, the taps are read one iteration ahead of the products, from registers:
    // the choice between the two positions of a tap then stays out of the path to a multiplier.
    constexpr unsigned AHEAD = CONFIG_T::shift_window ? 1 : 0;
    data_T taps[CONFIG_T::n_pixels][CONFIG_T::k * Cin];
    #pragma HLS ARRAY_PARTITION variable=taps complete dim=0
    // Results written to the output one iteration after they are computed, from these registers: the output
    // has one register per value of the frame, and Vivado copied the last adder in front of each of them.
    // Not worth an iteration when the frame takes only a few.
    constexpr unsigned LATE = CONFIG_T::n_partitions >= 4 ? 1 : 0;
    res_T result[CONFIG_T::n_pixels][Cout];
    #pragma HLS ARRAY_PARTITION variable=result complete dim=0
PartitionLoop:
    for (unsigned it = 0; it < CONFIG_T::n_partitions + AHEAD + LATE; it++) {
        // No `rewind` here: with it Vitis HLS 2024.2 gives a WRONG RTL when frames follow each other
        // (the gather of the last partitions reads the next frame), while C simulation passes. The
        // co-simulation of a convolution and a Dense layer over a few events shows it.
        #pragma HLS PIPELINE II=CONFIG_T::reuse_factor
        if (AHEAD == 0 && it < CONFIG_T::n_partitions) {
            hex_lb_gather<CONFIG_T, data_T>(
                input, it, window, taps, std::integral_constant<bool, CONFIG_T::shift_window>());
        }
        if (LATE == 1 && it >= AHEAD + LATE) {
        WriteLate:
            for (unsigned i = 0; i < CONFIG_T::n_pixels * Cout; i++) {
                #pragma HLS UNROLL
                output[(it - AHEAD - LATE) * CONFIG_T::n_pixels * Cout + i] = result[i / Cout][i % Cout];
            }
        }
        if (it >= AHEAD && it < CONFIG_T::n_partitions + AHEAD) {
            const unsigned i_part = it - AHEAD;
        PixelLoop:
            for (unsigned i_pxl = 0; i_pxl < CONFIG_T::n_pixels; i_pxl++) {
                #pragma HLS UNROLL
                res_T res_out[Cout];
                #pragma HLS ARRAY_PARTITION variable=res_out complete
                hex_lb_pixel_mac<CONFIG_T, data_T, w_T, b_T, res_T>(taps[i_pxl], weights, bias, res_out);
            Write:
                for (unsigned o = 0; o < Cout; o++) {
                    #pragma HLS UNROLL
                    if (LATE == 1) {
                        result[i_pxl][o] = res_out[o];
                    } else {
                        output[(i_part * CONFIG_T::n_pixels + i_pxl) * Cout + o] = res_out[o];
                    }
                }
            }
        }
        if (AHEAD == 1 && it < CONFIG_T::n_partitions) {
            hex_lb_gather<CONFIG_T, data_T>(
                input, it, window, taps, std::integral_constant<bool, CONFIG_T::shift_window>());
        }
    }
}

// Block ir of the ring sums of one pixel times its slice of the weights, summed. As the head of
// hex_lb_mac_block, but the ring sums have been shifted: block ir is always the first one, read from
// registers without a multiplexer. The accumulation is a separate step in the loop below.
template <class w_T, typename CONFIG_T>
void hex_lb_mac_products(
    const typename CONFIG_T::ringsum_t ring_sum[CONFIG_T::num_weight_rows * CONFIG_T::n_chan],
    const w_T block[DIV_ROUNDUP(CONFIG_T::num_weight_rows * CONFIG_T::n_chan, CONFIG_T::reuse_factor)][CONFIG_T::n_filt],
    typename CONFIG_T::accum_t part[CONFIG_T::n_filt]
) {
    #pragma HLS INLINE
    typedef typename CONFIG_T::accum_t acc_T;
    typedef typename CONFIG_T::ringsum_t ring_T;
    constexpr unsigned N_IN   = CONFIG_T::num_weight_rows * CONFIG_T::n_chan;
    constexpr unsigned IN_PER = DIV_ROUNDUP(N_IN, CONFIG_T::reuse_factor);
    for (unsigned o = 0; o < CONFIG_T::n_filt; o++) {
        #pragma HLS UNROLL
        acc_T sum = 0;
        for (unsigned j = 0; j < IN_PER; j++) {
            #pragma HLS UNROLL
            sum += (acc_T)CONFIG_T::template product<ring_T, w_T>::product(ring_sum[j], block[j][o]);
        }
        part[o] = sum;
    }
}

// The slice of the weights for block ir, zero beyond the last one (reuse_factor does not divide the
// number of ring sums).
//
// Each weight is chosen among its reuse_factor values, wired first, as the taps are in
// hex_lb_gather_partition. Read at an address (ir * IN_PER + j) * n_filt + o, the weights went to as many
// small ROMs as half the reads of a cycle, and Vitis computed the ROM and the row of each address
// with a division: 124 DSP for that alone with 19 taps, 4 channels and a reuse_factor of 4 (76 ROMs).
template <class w_T, typename CONFIG_T>
void hex_lb_weight_block(
    unsigned ir,
    w_T weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    w_T block[DIV_ROUNDUP(CONFIG_T::num_weight_rows * CONFIG_T::n_chan, CONFIG_T::reuse_factor)][CONFIG_T::n_filt]
) {
    #pragma HLS INLINE
    constexpr unsigned N_IN   = CONFIG_T::num_weight_rows * CONFIG_T::n_chan;
    constexpr unsigned IN_PER = DIV_ROUNDUP(N_IN, CONFIG_T::reuse_factor);
    for (unsigned j = 0; j < IN_PER; j++) {
        #pragma HLS UNROLL
        for (unsigned o = 0; o < CONFIG_T::n_filt; o++) {
            #pragma HLS UNROLL
            w_T choices[CONFIG_T::reuse_factor];
            #pragma HLS ARRAY_PARTITION variable=choices complete
            for (unsigned r = 0; r < CONFIG_T::reuse_factor; r++) {
                #pragma HLS UNROLL
                const unsigned in_idx = r * IN_PER + j;
                if (in_idx < N_IN) {
                    choices[r] = weights[in_idx * CONFIG_T::n_filt + o];
                } else {
                    choices[r] = 0;
                }
            }
            block[j][o] = choices[ir];
        }
    }
}

// reuse_factor > 1 in the `dataflow` style: the products folded over reuse_factor cycles BY
// CONSTRUCTION, as in the io_stream kernels (hex_lb_fused_folded, and the comment of
// hex_lb_mac_stream_folded for what leaving it to the tool gave). One loop pipelined at II=1, in
// which a partition takes reuse_factor iterations of products; what comes before and after them is
// done meanwhile for its neighbors (the four steps below).
template <class data_T, class w_T, class b_T, class res_T, typename CONFIG_T>
void hex_conv_linebuffer_impl(
    data_T input  [CONFIG_T::n_frames * CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    w_T    weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    b_T    bias   [CONFIG_T::n_filt],
    res_T  output [CONFIG_T::n_pixels * CONFIG_T::n_partitions * CONFIG_T::n_filt],
    std::integral_constant<int, 1>  // folded
) {
    #pragma HLS INLINE
    typedef typename CONFIG_T::accum_t acc_T;
    typedef typename CONFIG_T::ringsum_t ring_T;
    constexpr unsigned Cin    = CONFIG_T::n_chan;
    constexpr unsigned Cout   = CONFIG_T::n_filt;
    constexpr unsigned N_IN   = CONFIG_T::num_weight_rows * Cin;
    constexpr unsigned RF     = CONFIG_T::reuse_factor;
    constexpr unsigned IN_PER = DIV_ROUNDUP(N_IN, RF);

    #pragma HLS ARRAY_PARTITION variable=weights complete
    ring_T ring_sum[CONFIG_T::n_pixels][N_IN];
    #pragma HLS ARRAY_PARTITION variable=ring_sum complete dim=0
    acc_T acc[CONFIG_T::n_pixels][Cout];
    #pragma HLS ARRAY_PARTITION variable=acc complete dim=0
    data_T window[CONFIG_T::window_length * CONFIG_T::n_chan];  // hex_lb_gather
    #pragma HLS ARRAY_PARTITION variable=window complete
    // Four steps, each one iteration behind the previous one and reading its result from registers:
    // gather and ring sums, products, accumulation, output. What is in different iterations cannot
    // be chained by Vitis nor merged by Vivado:
    //  - the multiplexers of the gather into a multiplier;
    //  - the sum of the products into the accumulator (it was: 5.3 ns estimated for a 5 ns clock with
    //    19 taps and 4 channels);
    //  - the last addition into the output, which is one register per value of the frame: Vivado
    //    copied the adder in front of each of them (8x8, 4 -> 8 channels, reuse_factor 7: 44 000 of the
    //    47 000 LUT, where Vitis announced 12 600 in all).
    acc_T part[CONFIG_T::n_pixels][Cout];
    #pragma HLS ARRAY_PARTITION variable=part complete dim=0
    res_T result[CONFIG_T::n_pixels][Cout];
    #pragma HLS ARRAY_PARTITION variable=result complete dim=0
    ap_uint<hex_lb_bits(RF)> ir = RF - 1;                         // block of products
    ap_uint<hex_lb_bits(RF)> ir_acc = 0;                          // block being accumulated
    ap_uint<hex_lb_bits(CONFIG_T::n_partitions)> i_next = 0;  // partition to gather
    ap_uint<hex_lb_bits(CONFIG_T::n_partitions)> i_part = 0;  // partition being multiplied
    ap_uint<hex_lb_bits(CONFIG_T::n_partitions)> i_acc = 0;   // partition being accumulated
    ap_uint<hex_lb_bits(CONFIG_T::n_partitions)> i_out = 0;   // partition to write
    bool valid = false, valid_acc = false, valid_out = false;
    // Weights of block ir, chosen one iteration ahead like its ring sums: chosen in the iteration of the
    // products, they were chained into the multipliers (0.8 to 0.9 ns less slack after logic synthesis).
    w_T block[IN_PER][Cout];
    #pragma HLS ARRAY_PARTITION variable=block complete dim=0
ReuseLoop:
    for (unsigned it = 0; it < CONFIG_T::n_partitions * RF + 3; it++) {
        #pragma HLS PIPELINE II=1
        for (unsigned i_pxl = 0; i_pxl < CONFIG_T::n_pixels; i_pxl++) {
            #pragma HLS UNROLL
            for (unsigned o = 0; o < Cout; o++) {
                #pragma HLS UNROLL
                if (valid_out) {
                    output[((unsigned)i_out * CONFIG_T::n_pixels + i_pxl) * Cout + o] = result[i_pxl][o];
                }
                const acc_T base = (ir_acc == 0) ? (acc_T)bias[o] : acc[i_pxl][o];
                const acc_T total = base + part[i_pxl][o];
                acc[i_pxl][o] = total;
                result[i_pxl][o] = (res_T)total;
            }
            hex_lb_mac_products<w_T, CONFIG_T>(ring_sum[i_pxl], block, part[i_pxl]);
        }
        i_out = i_acc;
        valid_out = valid_acc && ir_acc == RF - 1;
        ir_acc = ir;
        i_acc = i_part;
        valid_acc = valid;
        if (ir == RF - 1) {
            data_T taps[CONFIG_T::n_pixels][CONFIG_T::k * Cin];
            #pragma HLS ARRAY_PARTITION variable=taps complete dim=0
            hex_lb_gather<CONFIG_T, data_T>(
                input, (unsigned)i_next, window, taps, std::integral_constant<bool, CONFIG_T::shift_window>());
            for (unsigned i_pxl = 0; i_pxl < CONFIG_T::n_pixels; i_pxl++) {
                #pragma HLS UNROLL
                hex_lb_ring_sums<CONFIG_T, data_T>(taps[i_pxl], ring_sum[i_pxl]);
            }
            i_part = i_next;
            i_next = (i_next == CONFIG_T::n_partitions - 1) ? 0 : (unsigned)i_next + 1;
            valid = true;
            ir = 0;
        } else {
            for (unsigned i_pxl = 0; i_pxl < CONFIG_T::n_pixels; i_pxl++) {
                #pragma HLS UNROLL
                for (unsigned i = 0; i < N_IN; i++) {  // next block first: see hex_lb_mac_products
                    #pragma HLS UNROLL
                    ring_sum[i_pxl][i] = (i + IN_PER < N_IN) ? ring_sum[i_pxl][(i + IN_PER) % N_IN] : (ring_T)0;
                }
            }
            ir = ir + 1;
        }
        hex_lb_weight_block<w_T, CONFIG_T>((unsigned)ir, weights, block);
    }
}

// The whole frame in one cycle, by blocks of pixels (hex_lb_blocks).
template <class data_T, class w_T, class b_T, class res_T, typename CONFIG_T>
void hex_conv_linebuffer_impl(
    data_T input  [CONFIG_T::n_frames * CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    w_T    weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    b_T    bias   [CONFIG_T::n_filt],
    res_T  output [CONFIG_T::n_pixels * CONFIG_T::n_partitions * CONFIG_T::n_filt],
    std::integral_constant<int, 2>
) {
    #pragma HLS INLINE
    #pragma HLS ARRAY_PARTITION variable=weights complete
    constexpr unsigned SIZE = hex_lb_blocks<CONFIG_T>::size;
    constexpr unsigned KC   = CONFIG_T::k * CONFIG_T::n_chan;
    constexpr unsigned Cout = CONFIG_T::n_filt;
    data_T taps[CONFIG_T::n_pixels][KC];
    #pragma HLS ARRAY_PARTITION variable=taps complete dim=0
FrameLoop:
    for (unsigned it = 0; it < 1; it++) {  // for the pragma: in the `dataflow` style, no other holds here
        #pragma HLS PIPELINE II=1
        hex_lb_gather_partition<CONFIG_T, data_T>(input, 0, taps);
        for (unsigned b = 0; b < CONFIG_T::n_pixels / SIZE; b++) {
            #pragma HLS UNROLL
            data_T block[SIZE][KC];
            #pragma HLS ARRAY_PARTITION variable=block complete dim=0
            res_T result[SIZE][Cout];
            #pragma HLS ARRAY_PARTITION variable=result complete dim=0
            for (unsigned i = 0; i < SIZE * KC; i++) {
                #pragma HLS UNROLL
                block[i / KC][i % KC] = taps[b * SIZE + i / KC][i % KC];
            }
            hex_lb_block_mac<CONFIG_T, SIZE, data_T, w_T, b_T, res_T>(block, weights, bias, result);
            for (unsigned i = 0; i < SIZE * Cout; i++) {
                #pragma HLS UNROLL
                output[b * SIZE * Cout + i] = result[i / Cout][i % Cout];
            }
        }
    }
}

template <class data_T, class w_T, class b_T, class res_T, typename CONFIG_T>
void hex_conv_linebuffer(
    data_T input  [CONFIG_T::n_frames * CONFIG_T::in_height * CONFIG_T::in_width * CONFIG_T::n_chan],
    w_T    weights[CONFIG_T::num_weight_rows * CONFIG_T::n_chan * CONFIG_T::n_filt],
    b_T    bias   [CONFIG_T::n_filt],
    res_T  output [CONFIG_T::n_pixels * CONFIG_T::n_partitions * CONFIG_T::n_filt]
) {
    static_assert(CONFIG_T::n_frames * CONFIG_T::out_height * CONFIG_T::out_width ==
                      CONFIG_T::n_pixels * CONFIG_T::n_partitions,
                  "hex_conv_linebuffer: n_pixels must divide the number of output pixels");
    #pragma HLS FUNCTION_INSTANTIATE variable=weights,bias
    #pragma HLS ARRAY_PARTITION variable=bias complete
    hex_conv_linebuffer_impl<data_T, w_T, b_T, res_T, CONFIG_T>(
        input, weights, bias, output,
        std::integral_constant<int, CONFIG_T::folded ? 1 : hex_lb_blocks<CONFIG_T>::value ? 2 : 0>());
}

} // namespace nnet

#endif // NNET_HEX_CONV_LINEBUFFER_H_
