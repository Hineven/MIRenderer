/*
 * Created: 2024/9/16
 * Author:  hineven
 * See LICENSE for licensing.
 */
#include <gtest/gtest.h>
#include <infra_impl/infra.h>
#include <core/blobres.h>

#include <filesystem>
#include <fstream>

TEST(InfraTest, InfraCreate) {
    using namespace mi;
    auto infra = std::make_unique<MyInfra>();
}

TEST(InfraTest, InfraCompileShader) {
    using namespace mi;
    TransferInfra(std::make_unique<MyInfra>());
    GetInfra().Init();
    std::string error;
    std::vector<uint32_t> spirv = GetInfra().CompileHLSLToSPIRV(L"", "main", "cs_6_3", "[numthreads(1, 1, 1)] void main() { }", {}, {}, error);
    EXPECT_TRUE(spirv.size() > 0) << error;
    GetInfra().Shutdown();
    DestroyInfra();
}

TEST(InfraTest, InfraResourceIO) {
    using namespace mi;
    TransferInfra(std::make_unique<MyInfra>());
    GetInfra().Init();
    auto resource = GetInfra().RIO_Open(
            "resources/test.txt",
            MIInfraResourceHintType::kBlob,
            BlobResourceAccessFlagBits::kAll);
    {
        int data[64];
        for (int i = 0; i < 64; i++) {
            data[i] = i;
        }
        resource->WriteBlob(0, 64 * 4, data);
    }
    {
        int data2[64];
        auto fut = resource->Async_ReadBlob(0, 64 * 4, data2);
        fut.wait();
        for (int i = 0; i < 64; i++) {
            EXPECT_EQ(data2[i], i);
        }
    }
    {
        int data3[64];
        resource->ReadBlob(0, 64 * 4, data3);
        for(int i = 0; i < 64; i++) {
            data3[i] = 1023 - i;
        }
        resource->Async_WriteBlob(0, 64 * 4, data3).wait();
        resource->ReadBlob(0, 64 * 4, data3);
        for(int i = 0; i < 64; i++) {
            EXPECT_EQ(data3[i], 1023 - i);
        }
    }
    GetInfra().Shutdown();
    DestroyInfra();
}

TEST(InfraTest, InfraThreadLaunch) {
    using namespace mi;
    // Test the thread launch function
    TransferInfra(std::make_unique<MyInfra>());
    GetInfra().Init();
    volatile int v = 0;
    auto thread = GetInfra().LaunchThread(ThreadPerformanceType::kHigh, [&v]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        v = 1;
    });
    EXPECT_TRUE(thread);
    if(thread) {
        thread.value()->join();
        EXPECT_TRUE(v == 1);
    }
    GetInfra().Shutdown();
    DestroyInfra();
}

class InfraShaderCacheTest : public ::testing::Test {
protected:
    struct CompileResult {
        std::vector<uint32_t> spirv;
        std::string error;
        uint64_t source_hash = 0;
    };

    void SetUp() override {
        root_ = std::filesystem::temp_directory_path() / "mi_shader_cache_test";
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
        std::filesystem::create_directories(root_ / "resources" / "shaders", ec);
        previous_working_directory_ = std::filesystem::current_path();
        std::filesystem::current_path(root_);
        mi::TransferInfra(std::make_unique<mi::MyInfra>(false, (root_ / "resources").string()));
        mi::GetInfra().Init();
        shader_path_ = root_ / "resources" / "shaders" / "cache_test.hlsl";
    }

    void TearDown() override {
        mi::GetInfra().Shutdown();
        mi::DestroyInfra();
        std::filesystem::current_path(previous_working_directory_);
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }

    CompileResult Compile(const std::string& source, const std::string& entry = "main") {
        std::ofstream(shader_path_, std::ios::trunc).write(source.data(), source.size());
        CompileResult result;
        result.spirv = mi::GetInfra().CompileHLSLToSPIRV(
            shader_path_.c_str(), entry, "cs_6_3", source, {}, {},
            result.error, nullptr, &result.source_hash);
        return result;
    }

    std::vector<std::filesystem::path> CacheFiles() const {
        std::vector<std::filesystem::path> files;
        const auto directory = root_ / "temp" / "shader_cache";
        std::error_code ec;
        for (std::filesystem::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->is_regular_file() && it->path().extension() == ".spv") {
                files.push_back(it->path());
            }
        }
        return files;
    }

    std::filesystem::path root_;
    std::filesystem::path previous_working_directory_;
    std::filesystem::path shader_path_;
};

TEST_F(InfraShaderCacheTest, ReusesIdenticalCompilation) {
    const std::string source = "[numthreads(1, 1, 1)] void main() { }";
    auto first = Compile(source);
    ASSERT_FALSE(first.spirv.empty()) << first.error;
    auto files = CacheFiles();
    ASSERT_EQ(files.size(), 1u);

    const auto old_time = std::filesystem::file_time_type::clock::now() - std::chrono::hours(24);
    std::filesystem::last_write_time(files[0], old_time);
    auto second = Compile(source);
    ASSERT_FALSE(second.spirv.empty()) << second.error;
    EXPECT_EQ(second.spirv, first.spirv);
    EXPECT_EQ(second.source_hash, first.source_hash);
    EXPECT_EQ(std::filesystem::last_write_time(files[0]), old_time);
    EXPECT_EQ(CacheFiles().size(), 1u);
}

TEST_F(InfraShaderCacheTest, DetectsSourceAndEntryPointChanges) {
    const std::string source =
        "[numthreads(1, 1, 1)] void main() { }\n"
        "[numthreads(1, 1, 1)] void other() { }\n";
    auto first = Compile(source);
    ASSERT_FALSE(first.spirv.empty()) << first.error;

    auto edited = Compile(source + "float source_edit() { return 1.0f; }\n");
    ASSERT_FALSE(edited.spirv.empty()) << edited.error;
    EXPECT_NE(edited.source_hash, first.source_hash);

    auto other_entry = Compile(source, "other");
    ASSERT_FALSE(other_entry.spirv.empty()) << other_entry.error;
    EXPECT_EQ(other_entry.source_hash, first.source_hash);
    EXPECT_EQ(CacheFiles().size(), 3u);
}

TEST_F(InfraShaderCacheTest, DetectsIncludeChanges) {
    const auto include_path = root_ / "resources" / "shaders" / "cache_test_include.hlsl";
    std::ofstream(include_path) << "#define CACHE_TEST_VALUE 1\n";
    const std::string source =
        "#include \"cache_test_include.hlsl\"\n"
        "[numthreads(1, 1, 1)] void main() { uint value = CACHE_TEST_VALUE; }\n";
    auto first = Compile(source);
    ASSERT_FALSE(first.spirv.empty()) << first.error;

    std::ofstream(include_path, std::ios::trunc) << "#define CACHE_TEST_VALUE 2\n";
    auto edited = Compile(source);
    ASSERT_FALSE(edited.spirv.empty()) << edited.error;
    EXPECT_NE(edited.source_hash, first.source_hash);
    EXPECT_EQ(CacheFiles().size(), 2u);
}

TEST_F(InfraShaderCacheTest, RebuildsCorruptedCache) {
    const std::string source = "[numthreads(1, 1, 1)] void main() { }";
    auto first = Compile(source);
    ASSERT_FALSE(first.spirv.empty()) << first.error;
    auto files = CacheFiles();
    ASSERT_EQ(files.size(), 1u);
    std::ofstream(files[0], std::ios::binary | std::ios::trunc) << "bad";

    auto rebuilt = Compile(source);
    ASSERT_FALSE(rebuilt.spirv.empty()) << rebuilt.error;
    EXPECT_EQ(rebuilt.spirv, first.spirv);
    EXPECT_GT(std::filesystem::file_size(files[0]), first.spirv.size() * sizeof(uint32_t));
}

TEST_F(InfraShaderCacheTest, DoesNotCacheCompileErrors) {
    auto result = Compile("this is not valid HLSL");
    EXPECT_TRUE(result.spirv.empty());
    EXPECT_FALSE(result.error.empty());
    EXPECT_TRUE(CacheFiles().empty());
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}