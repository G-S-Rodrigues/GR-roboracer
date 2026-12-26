cmake_minimum_required(VERSION 3.16)
project(roboracer_evaluation)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# ament_cmake rather than ament_python so the tier labels below exist:
# `check.sh --fast` selects tests by ctest label, and an ament_python
# package's pytest run would pull the tier-2 launch test into tier 1.
ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS scripts/roboracer_evaluation_node
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  foreach(tier1_test availability error align map_accuracy frame_fit qualification line_score)
    ament_add_pytest_test(test_${tier1_test} test/test_${tier1_test}.py
      APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
    )
    set_tests_properties(test_${tier1_test} PROPERTIES LABELS "tier1")
  endforeach()

  # EVAL-1050: named test_evaluation_node_shutdown.py, so it cannot go
  # through the test_${tier1_test}.py loop above.
  ament_add_pytest_test(test_evaluation_node_shutdown
    test/test_evaluation_node_shutdown.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
  )
  set_tests_properties(test_evaluation_node_shutdown PROPERTIES
    LABELS "tier1")

  find_package(launch_testing_ament_cmake REQUIRED)
  add_launch_test(test/test_evaluation_node.py
    TIMEOUT 30
    LABELS "tier2"
  )
  add_launch_test(test/test_evaluation_node_pose.py
    TIMEOUT 30
    LABELS "tier2"
  )
endif()

ament_package()
