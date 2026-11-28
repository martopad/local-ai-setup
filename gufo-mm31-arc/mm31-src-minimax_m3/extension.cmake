# MiniMax M3.1 model extension.
#
# Two tiers:
#   gufo_minimax_m3      host tier: probe, metadata, inventory, runner, tokenizer.
#   gufo_minimax_m3_hip  provider tier: text-provider + drivers + HIP kernels.

gufo_extension_target(
  NAME gufo_minimax_m3
  SOURCES
    probe.cpp
    model_data.cpp
    runner.cpp
    tokenizer.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
)

if(TARGET gufo_minimax_m3)
  target_include_directories(gufo_minimax_m3 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_minimax_m3_hip
  SOURCES
    provider.cpp
    drivers.cpp
    kernels/m3_rocm_backend.hip.cpp
    kernels/m3_gpu_encoder.hip.cpp
    kernels/m3_gpu_session.hip.cpp
  LINK_LIBRARIES
    gufo_minimax_m3
    gufo_ext_runtime
    gufo_ext_hip
    gufo_logging
)

if(TARGET gufo_minimax_m3_hip)
  target_include_directories(gufo_minimax_m3_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  gufo_extension_hip_sources(gufo_minimax_m3_hip
    SOURCES
      kernels/m3_rocm_backend.hip.cpp
      kernels/m3_gpu_encoder.hip.cpp
      kernels/m3_gpu_session.hip.cpp
  )
  target_compile_options(gufo_minimax_m3_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only>)
endif()
