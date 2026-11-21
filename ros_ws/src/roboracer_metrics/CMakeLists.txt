cmake_minimum_required(VERSION 3.16)
project(roboracer_metrics)

find_package(ament_cmake REQUIRED)
find_package(roboracer_common REQUIRED)
find_package(roboracer_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_srvs REQUIRED)

add_library(${PROJECT_NAME} SHARED src/metrics_accumulator.cpp)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
target_include_directories(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

add_executable(${PROJECT_NAME}_node src/node.cpp)
target_compile_features(${PROJECT_NAME}_node PUBLIC cxx_std_17)
# Only the node depends on roboracer_common: the accumulator stays a ROS-free,
# track-model-free consumer of a plain length, so its tier-1 tests need no track.
target_link_libraries(${PROJECT_NAME}_node ${PROJECT_NAME} roboracer_common::roboracer_common)
ament_target_dependencies(${PROJECT_NAME}_node
  roboracer_interfaces rclcpp sensor_msgs std_srvs
)

install(TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  LIBRARY DESTINATION lib
)
install(TARGETS ${PROJECT_NAME}_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(metrics_accumulator_test test/metrics_accumulator_test.cpp)
  set_target_properties(gtest gtest_main PROPERTIES
    EXPORT_COMPILE_COMMANDS OFF
  )
  target_link_libraries(metrics_accumulator_test ${PROJECT_NAME})
  set_tests_properties(metrics_accumulator_test PROPERTIES LABELS "tier1")

  find_package(launch_testing_ament_cmake REQUIRED)
  add_launch_test(test/test_metrics_finalize.py
    TIMEOUT 30
    LABELS "tier2"
  )
  add_launch_test(test/test_metrics_started.py
    TIMEOUT 30
    LABELS "tier2"
  )
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_package()
