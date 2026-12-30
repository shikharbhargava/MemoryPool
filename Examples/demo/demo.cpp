// All figures printed here are measured, not computed from constants.

#include <future>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>
#include <filesystem>
#include <unordered_set>
#include <cstring>
#if defined(__linux__)
#include <pthread.h>
#endif

#include "Examples.h"
#include "ArgParser.h"

#include <opencv2/opencv.hpp>

using memorypool::MemoryPool;
using memorypool::MemoryPoolPtr;
using memorypool::ScratchScope;
using Arguments::ArgParser;
using Arguments::ArgTypes;

namespace
{

constexpr double MiB = 1024.0 * 1024.0;

void set_thread_name(const std::string& name)
{
#if defined(__linux__)
  // Linux limits thread names to 15 characters plus the null terminator.
  const std::string thread_name = name.substr(0, 15);
  const int error = pthread_setname_np(pthread_self(), thread_name.c_str());
  if (error != 0)
    std::cerr << "Unable to name thread '" << thread_name << "': " << std::strerror(error) << "\n";
#else
  (void)name;
#endif
}

struct Pipeline
{
  examples::FrameEnhancer enhancer;
  examples::Normalizer normalizer;
  examples::MotionScorer scorer;

  MemoryPoolPtr<std::byte> pool = nullptr;  // nullptr: member mode

  explicit Pipeline(MemoryPoolPtr<std::byte> pool_in = nullptr, bool use_local = false, bool debug = false, const std::string& debug_dir = "")
    : enhancer(pool_in, use_local, debug, sub_dir(debug_dir, "enhancer")),
    normalizer(pool_in, use_local, debug, sub_dir(debug_dir, "normalizer")),
    scorer(pool_in, use_local, debug, sub_dir(debug_dir, "scorer")),
    pool(pool_in) {}

  // Each class writes files such as "out_inst0.png", so each needs its own folder.
  static std::string sub_dir(const std::string& dir, const char* name)
  {
    return dir.empty() ? dir : dir + "/" + name;
  }

  void run(const cv::Mat& frame)
  {
    if (!pool)
    {
      const cv::Mat enhanced = enhancer.process(frame);
      normalizer.process(enhanced);
      scorer.process(frame);
      return;
    }
    // Each output is borrowed only for as long as someone needs it.
    const std::size_t pixels = frame.total();
    ScratchScope frame_scope(*pool, { pixels * frame.elemSize() });
    cv::Mat enhanced = frame_scope.mat(frame.rows, frame.cols, frame.type());
    enhancer.process(frame, enhanced);
    {
      ScratchScope scope(*pool, { pixels * CV_ELEM_SIZE(CV_32FC3) });
      cv::Mat normalized = scope.mat(frame.rows, frame.cols, CV_32FC3);
      normalizer.process(enhanced, normalized);
      // use `normalized` here
    }
    {
      ScratchScope scope(*pool, { pixels * sizeof(float) });
      cv::Mat score = scope.mat(frame.rows, frame.cols, CV_32FC1);
      scorer.process(frame, score);
      // use `score` here
    }
  }
  std::size_t member_bytes() const
  {
    return enhancer.member_bytes() + normalizer.member_bytes() + scorer.member_bytes();
  }

  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;
  Pipeline(Pipeline&&) = delete;
  Pipeline& operator=(Pipeline&&) = delete;
};

}  // namespace

ArgParser parser_args(int argc, const char** argv)
{
  ArgParser parser;
  parser.addOption("input", "i", ArgTypes::STRING, "Input image path", true, false, "");
  parser.addOption("input_dir", "id", ArgTypes::STRING, "Input directory path (this option overrides --input)", true, false, "");
  parser.addOption("debug", "d", ArgTypes::BOOL, "Enable debug mode", false, false, "false");
  parser.addOption("debug_dir", "dd", ArgTypes::STRING, "Directory for debug output", true, false, "");
  parser.addOption("run_id", "r", ArgTypes::INT, "Run ID for debug output", true, false, "0");
  parser.addOption("threads", "t", ArgTypes::INT, "Number of threads", true, false, "3");
  parser.addOption("loops", "l", ArgTypes::INT, "Number of loops", true, false, "4");
  parser.addOption("mode", "m", ArgTypes::STRING, "Enable member mode ('m' for member, 'p' for pool)", true, true);
  parser.addOption("use_local", "u", ArgTypes::BOOL, "Enable use of local allocation (only applicable in member mode)", false, false, "false");
  parser.addOption("--cv_threads", "cv", ArgTypes::INT, "Number of cv's threads", true, false, "1");
  try
  {
    parser.parse(argc, argv);
  }
  catch (const std::exception &e)
  {
    std::cerr << "Error: " << e.what() << "\n";
    parser.printHelp();
    exit(1);
  }
  return parser;
}

// Supported image file extensions for input directory scanning.
const std::unordered_set<std::string> kImageExtensions = { ".png", ".jpg", ".jpeg", ".bmp", ".tiff" };

void run_threads(
  const std::vector<cv::Mat>& frames,
  int kThreads,
  int kLoops,
  bool debug,
  const std::string& debug_dir,
  bool member_mode,
  bool use_local)
{
  MemoryPoolPtr<std::byte> pool = nullptr;
  std::string mode;
  if (!member_mode)
  {
    std::cout << "Running in pool mode\n";
    pool = std::make_shared<MemoryPool<std::byte>>();
    mode = "pool";
  }
  else
  {
    std::cout << "Running in member mode\n";
    mode = "member";
  }
  std::vector<std::thread> threads;
  std::vector<std::promise<void>> ready(kThreads);
  std::promise<void> finish;
  auto finished = finish.get_future().share();
  std::vector<std::shared_ptr<Pipeline>> pipelines;

  for (int t = 0; t < kThreads; ++t)
  {
    // Created on the main thread, then moved to its own thread.
    auto pipeline = std::make_shared<Pipeline>(pool, use_local, debug, debug_dir + "/" + mode + "/thread_" + std::to_string(t));
    pipelines.push_back(pipeline);
    threads.emplace_back(
      [&frames = std::as_const(frames), &ready, finished, t, kLoops] (std::shared_ptr<Pipeline> pipeline)
      {
        set_thread_name("pipeline_" + std::to_string(t));
        for (int i = 0; i < kLoops; ++i)
        {
          pipeline->run(frames[i % frames.size()]);
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ready[t].set_value();
        finished.wait();  // keep the arena alive while main reads stats
      },
      pipelines.back());
  }
  for (auto& r : ready) r.get_future().wait();
  memorypool::PoolStats stats;
  if (pool) stats = pool->stats();
  double member_total = 0;
  for (const auto& pipeline : pipelines)
    member_total += static_cast<double>(pipeline->member_bytes());
  finish.set_value();
  for (auto& t : threads) t.join();
  std::cout << "Scratch memory, " << kThreads << " threads, one pipeline each\n"
    << "  class members: " << member_total / MiB << " MiB\n"
    << "  memory pool   : " << static_cast<double>(stats.reserved) / MiB << " MiB\n"
    << "  hits " << stats.hits << ", blocks allocated " << stats.misses
    << ", violations " << stats.violations
    << ", fallbacks " << ScratchScope::fallback_count() << "\n";
}

int main(int argc, const char** argv)
{
  set_thread_name("demo_main");
  ArgParser parser = parser_args(argc, argv);
  bool debug = parser.get<bool>("debug");
  int run_id = parser.get<int>("run_id");
  size_t cv_threads = parser.get<int>("cv_threads");
  cv::setNumThreads(cv_threads);
  std::string debug_dir = parser.get<std::string>("debug_dir");
  if (debug)
  {
    if (debug_dir.empty())
    {
      std::cerr << "Debug mode requires a debug directory.\n";
      return 1;
    }
    else
    {
      // make sure the debug directory exists
      debug_dir = std::filesystem::absolute(debug_dir + "/run_" + std::to_string(run_id));
      std::filesystem::create_directories(debug_dir);
    }
  }
  std::string input_path = parser.get<std::string>("input");

  std::vector<cv::Mat> frames;
  std::string input_dir = parser.get<std::string>("input_dir");
  if (!input_path.empty()) frames.push_back(cv::imread(input_path));
  else if (!input_dir.empty())
  {
    for (const auto& entry : std::filesystem::directory_iterator(input_dir))
    {
      if (entry.is_regular_file())
      {
        const std::string ext = entry.path().extension().string();
        if (kImageExtensions.count(ext))
        {
          frames.push_back(cv::imread(entry.path().string()));
        }
      }
    }
  }
  if (frames.empty())
  {
    frames.push_back(cv::Mat(1080, 1920, CV_8UC3, cv::Scalar(100, 120, 140)));
  }

  const int kThreads = parser.get<int>("threads");
  const int kLoops = frames.size() == 1 ? parser.get<int>("loops") : frames.size();
  const std::string mode = parser.get<std::string>("mode");
  if (mode != "m" && mode != "p")
  {
    std::cerr << "Invalid mode: " << mode << "\n";
    return 1;
  }
  bool member_mode = (mode == "m");
  bool use_local = parser.get<bool>("use_local");
  run_threads(frames, kThreads, kLoops, debug, debug_dir, member_mode, use_local);
  return 0;
}
