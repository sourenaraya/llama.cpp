#include "common.cuh"
#include "fattn-tile.cuh"

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_tile_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 40,  40, type_K, type_V>(ctx, dst);
        } break;
        case  64: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 64,  64, type_K, type_V>(ctx, dst);
        } break;
        case  72: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 72,  72, type_K, type_V>(ctx, dst);
        } break;
        case  80: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 80,  80, type_K, type_V>(ctx, dst);
        } break;
        case  96: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 96,  96, type_K, type_V>(ctx, dst);
        } break;
        case 112: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<112, 112, type_K, type_V>(ctx, dst);
        } break;
        case 128: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<128, 128, type_K, type_V>(ctx, dst);
        } break;
        case 192: {
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_tile_case<192, 128, type_K, type_V>(ctx, dst);
        } break;
        case 256: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<256, 256, type_K, type_V>(ctx, dst);
        } break;
        case 320: {
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_tile_case<320, 256, type_K, type_V>(ctx, dst);
        } break;
        case 512: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<512, 512, type_K, type_V>(ctx, dst);
        } break;
        case 576: {
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_tile_case<576, 512, type_K, type_V>(ctx, dst);
        } break;
        default:
            GGML_ABORT("Unsupported head size");
    }
}

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    // Native q8_0 K/V in the RDNA2 tile loader: no f16 conversion of the cache. Fork-local experiment.
    if constexpr (GGML_CUDA_FA_Q8_0_Q8_0) {
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
#ifdef GGML_USE_HIP
        // Sparse-eligible shapes stay on the f16 path: the quantized loader does not implement sparse gather.
        const bool sparse_eligible = ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, 256, 256);
#else
        constexpr bool sparse_eligible = false;
#endif
        if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 &&
                K->ne[0] == 256 && V->ne[0] == 256 && logit_softcap == 0.0f &&
                !sparse_eligible &&
                !ggml_flash_attn_ext_bias_is_indexed(dst) &&
                GGML_CUDA_CC_IS_RDNA2(cc) &&
                ggml_is_contiguously_allocated(K) && ggml_is_contiguously_allocated(V)) {
            // Direct case call: switch_head_size<Q8_0, Q8_0> would instantiate every head size, and only 256 has an instance.
            ggml_cuda_flash_attn_ext_tile_case<256, 256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
            return;
        }
    }

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}
