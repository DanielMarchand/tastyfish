/**
 * Dependency smoke tests – verify every vcpkg-installed library is
 * findable, linkable, and minimally functional.
 */
#include <gtest/gtest.h>

// ---- Eigen3 ----
#include <Eigen/Dense>

TEST(DepSmoke, Eigen3) {
    Eigen::Vector3f v(1.0f, 2.0f, 3.0f);
    EXPECT_FLOAT_EQ(v.norm(), std::sqrt(14.0f));

    Eigen::Matrix3f m = Eigen::Matrix3f::Identity();
    Eigen::Vector3f r = m * v;
    EXPECT_FLOAT_EQ(r.x(), 1.0f);
    EXPECT_FLOAT_EQ(r.z(), 3.0f);
}

// ---- cereal ----
#include <cereal/archives/binary.hpp>
#include <cereal/types/vector.hpp>
#include <sstream>

TEST(DepSmoke, Cereal) {
    std::stringstream ss;
    {
        cereal::BinaryOutputArchive oar(ss);
        std::vector<int> data = {10, 20, 30};
        oar(data);
    }
    {
        cereal::BinaryInputArchive iar(ss);
        std::vector<int> out;
        iar(out);
        ASSERT_EQ(out.size(), 3u);
        EXPECT_EQ(out[0], 10);
        EXPECT_EQ(out[2], 30);
    }
}

// ---- spdlog ----
#include <spdlog/spdlog.h>
#include <spdlog/sinks/ostream_sink.h>

TEST(DepSmoke, Spdlog) {
    auto sink   = std::make_shared<spdlog::sinks::ostream_sink_mt>(std::cout);
    auto logger = std::make_shared<spdlog::logger>("test", sink);
    logger->set_level(spdlog::level::info);
    logger->info("spdlog smoke test OK");
    SUCCEED();
}

// ---- SQLite3 ----
#include <sqlite3.h>

TEST(DepSmoke, SQLite3) {
    sqlite3* db = nullptr;
    int rc = sqlite3_open(":memory:", &db);
    ASSERT_EQ(rc, SQLITE_OK);
    ASSERT_NE(db, nullptr);

    const char* sql = "CREATE TABLE t(id INTEGER PRIMARY KEY, val TEXT);";
    char* err = nullptr;
    rc = sqlite3_exec(db, sql, nullptr, nullptr, &err);
    EXPECT_EQ(rc, SQLITE_OK) << (err ? err : "");
    if (err) sqlite3_free(err);

    sqlite3_close(db);
}

// ---- Polyscope ----
#ifdef TF_HAS_POLYSCOPE
#include <polyscope/polyscope.h>
#endif

// ---- DART ----
#ifdef TF_HAS_DART
#include <dart/simulation/World.hpp>
#include <dart/dynamics/Skeleton.hpp>
#endif

// ---- HDF5 ----
#include <hdf5.h>

#ifdef TF_HAS_POLYSCOPE
TEST(DepSmoke, Polyscope) {
    // Polyscope needs a display to fully init, so just verify the header links.
    // polyscope::init() would fail in headless CI, but we can check the
    // backend option strings exist.
    EXPECT_FALSE(polyscope::options::programName.empty() &&
                 "polyscope default programName should not be empty-string sentinel");
    SUCCEED() << "Polyscope header + link OK";
}
#endif

#ifdef TF_HAS_DART
TEST(DepSmoke, DartWorld) {
    auto world = dart::simulation::World::create();
    ASSERT_NE(world, nullptr);
    EXPECT_EQ(world->getNumSkeletons(), 0u);
    world->setGravity(Eigen::Vector3d(0.0, -9.81, 0.0));
    EXPECT_DOUBLE_EQ(world->getGravity().y(), -9.81);
}

TEST(DepSmoke, DartSkeleton) {
    auto skel = dart::dynamics::Skeleton::create("test_skel");
    ASSERT_NE(skel, nullptr);
    EXPECT_EQ(skel->getName(), "test_skel");
    EXPECT_EQ(skel->getNumBodyNodes(), 0u);
}
#endif

TEST(DepSmoke, HDF5) {
    // Just verify the library version is retrievable
    unsigned major, minor, release;
    herr_t status = H5get_libversion(&major, &minor, &release);
    EXPECT_GE(status, 0);
    EXPECT_GE(major, 1u);
    // Print for CI log
    std::cout << "HDF5 version: " << major << "." << minor << "." << release << "\n";
}
