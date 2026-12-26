cmake_minimum_required(VERSION 3.16)
project(roboracer_tyre_model)

find_package(ament_cmake REQUIRED)
find_package(yaml-cpp REQUIRED)

add_library(${PROJECT_NAME} SHARED src/tyre_model.cpp)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
target_include_directories(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(${PROJECT_NAME} PRIVATE yaml-cpp)

install(TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(tyre_model_test test/tyre_model_test.cpp)
  # The vendored gtest sources are third-party code and violate this repo's
  # clang-tidy rules. Keep authored targets in the compilation database.
  set_target_properties(gtest gtest_main PROPERTIES
    EXPORT_COMPILE_COMMANDS OFF
  )
  target_link_libraries(tyre_model_test ${PROJECT_NAME} yaml-cpp)
  target_compile_definitions(tyre_model_test PRIVATE
    ROBORACER_TYRE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/../../../config/vehicles/autodrive_roboracer_uncapped/tyres.yaml"
  )
  set_tests_properties(tyre_model_test PROPERTIES LABELS "tier1")
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(yaml-cpp)
ament_package()
