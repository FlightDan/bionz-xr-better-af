cmake_minimum_required(VERSION 3.16)
project(a7cr_fursuit_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(TIMVX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/TIM-VX")
set(TIMVX_INSTALL_DIR "${TIMVX_ROOT}/build/install")
set(VIVANTE_SDK_LIB "${TIMVX_ROOT}/prebuilt-sdk/x86_64_linux/lib")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../bin")

function(add_timvx_tool target_name src_file)
  add_executable(${target_name} ${src_file})
  target_include_directories(${target_name} PRIVATE "${TIMVX_INSTALL_DIR}/include")
  target_link_directories(${target_name} PRIVATE "${TIMVX_INSTALL_DIR}/lib" "${VIVANTE_SDK_LIB}")
  target_link_libraries(${target_name} PRIVATE tim-vx)
  set_target_properties(${target_name} PROPERTIES
    BUILD_RPATH "${TIMVX_INSTALL_DIR}/lib;${VIVANTE_SDK_LIB}"
    INSTALL_RPATH "${TIMVX_INSTALL_DIR}/lib;${VIVANTE_SDK_LIB}"
  )
  target_compile_options(${target_name} PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
  target_link_options(${target_name} PRIVATE -Wl,--disable-new-dtags)
endfunction()

add_timvx_tool(nbg_runner nbg_runner.cpp)
add_timvx_tool(pose_nbg_compiler pose_nbg_compiler.cpp)
