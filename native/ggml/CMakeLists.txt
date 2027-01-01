cmake_minimum_required(VERSION 3.20)
project(atelier_native_ggml LANGUAGES C CXX)

set(BUILD_SHARED_LIBS ON)
set(GGML_BACKEND_DL OFF)
set(GGML_NATIVE OFF)
set(LLAMA_BUILD_COMMON OFF)
set(LLAMA_BUILD_TESTS OFF)
set(LLAMA_BUILD_EXAMPLES OFF)
set(LLAMA_BUILD_TOOLS OFF)
set(WHISPER_BUILD_TESTS OFF)
set(WHISPER_BUILD_EXAMPLES OFF)
if(GGML_CUDA AND MSVC)
    # CUDA 13 CCCL requires the conforming MSVC preprocessor.
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()
add_subdirectory("${UPSTREAM_SOURCE}" upstream)

# The projects embed different GGML revisions. Distinct import names keep
# the Windows loader from linking either DLL to the other project's GGML.
foreach(name IN ITEMS ${ENGINE} ggml ggml-base ggml-cpu ggml-cuda ggml-vulkan)
    if(TARGET ${name})
        set_target_properties(${name} PROPERTIES OUTPUT_NAME "atelier-${ENGINE}-${name}")
    endif()
endforeach()
