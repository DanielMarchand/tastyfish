#include <gtest/gtest.h>

#ifdef TF_HAS_MPI
#include <mpi.h>

class MPIEnvironment : public ::testing::Environment {
public:
    void SetUp() override {
        int initialized = 0;
        MPI_Initialized(&initialized);
        if (!initialized) {
            MPI_Init(nullptr, nullptr);
        }
    }
    void TearDown() override {
        MPI_Finalize();
    }
};

TEST(MPITest, RankAndSize) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    EXPECT_GE(rank, 0);
    EXPECT_GE(size, 1);
}

TEST(MPITest, Allreduce) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    float local_val = static_cast<float>(rank + 1);
    float global_max = 0.0f;
    MPI_Allreduce(&local_val, &global_max, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);

    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    EXPECT_FLOAT_EQ(global_max, static_cast<float>(size));
}

// Register the environment so MPI_Init / MPI_Finalize are called once.
static auto* mpi_env = ::testing::AddGlobalTestEnvironment(new MPIEnvironment);

#else

TEST(MPITest, Disabled) {
    GTEST_SKIP() << "MPI support not enabled (TF_USE_MPI=OFF)";
}

#endif
