find_package(GTest REQUIRED)

# Helper: add a test target linked to tastyfish + gtest
function(tf_add_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE tastyfish GTest::GTest GTest::Main)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

tf_add_test(test_genome)
tf_add_test(test_sim_state)
tf_add_test(test_pbd)
tf_add_test(test_dependencies)

if(TF_USE_MPI)
    tf_add_test(test_mpi)
    # Run the MPI test with 2 ranks
    set_tests_properties(test_mpi PROPERTIES
        COMMAND "mpirun;-np;2;--oversubscribe;$<TARGET_FILE:test_mpi>"
    )
endif()
