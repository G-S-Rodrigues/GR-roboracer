cmake_minimum_required(VERSION 3.16)
project(roboracer_controller_map)

find_package(ament_cmake REQUIRED)
find_package(ackermann_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(roboracer_interfaces REQUIRED)
find_package(roboracer_controller_baseline REQUIRED)
find_package(roboracer_tyre_model REQUIRED)

add_library(${PROJECT_NAME} SHARED src/map_controller.cpp)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
target_include_directories(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(${PROJECT_NAME}
  roboracer_controller_baseline roboracer_tyre_model
)

add_executable(${PROJECT_NAME}_node src/node.cpp)
target_compile_features(${PROJECT_NAME}_node PUBLIC cxx_std_17)
target_link_libraries(${PROJECT_NAME}_node ${PROJECT_NAME})
ament_target_dependencies(${PROJECT_NAME}_node
  ackermann_msgs nav_msgs roboracer_interfaces rclcpp
)

install(TARGETS ${PROJECT_NAME}_node
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(map_controller_test test/map_controller_test.cpp)
  set_target_properties(gtest gtest_main PROPERTIES
    EXPORT_COMPILE_COMMANDS OFF
  )
  target_link_libraries(map_controller_test ${PROJECT_NAME})
  target_compile_definitions(map_controller_test PRIVATE
    ROBORACER_TYRE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/../../../config/vehicles/autodrive_roboracer_uncapped/tyres.yaml"
  )
  set_tests_properties(map_controller_test PROPERTIES LABELS "tier1")

  find_package(launch_testing_ament_cmake REQUIRED)
  add_launch_test(test/test_map_node.py
    TIMEOUT 30
    LABELS "tier2"
  )
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(roboracer_controller_baseline roboracer_tyre_model)
ament_package()
