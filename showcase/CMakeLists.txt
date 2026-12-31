cmake_minimum_required(VERSION 3.16)
project(galbot_offline_smoke LANGUAGES C CXX)
add_executable(smoke tests/smoke.cpp)
target_compile_features(smoke PRIVATE cxx_std_17)
