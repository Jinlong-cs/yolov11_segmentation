cmake_minimum_required(VERSION 3.10)
project(drivable_seg_rdk)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

find_library(HB_DNN hb_dnn)
find_library(HB_DNN_EXT hb_dnn_ext)
find_library(HB_SYS hb_sys)

if(NOT HB_DNN)
  message(FATAL_ERROR "hb_dnn not found. Please build on RDK X5 environment.")
endif()

add_executable(drivable_infer
  main.cpp
  drivable_infer.cpp
)

target_include_directories(drivable_infer PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(drivable_infer
  ${OpenCV_LIBS}
  ${HB_DNN}
  ${HB_DNN_EXT}
  ${HB_SYS}
  pthread
)
