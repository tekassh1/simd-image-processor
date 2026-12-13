#pragma once

#include <vector>
#include <thread>
#include <queue>
#include <condition_variable>
#include <mutex>
#include <functional>
#include <exception>
#include <stdexcept>

class ThreadPool {

public:
	ThreadPool(const std::size_t n) {
		if (n == 0) {
    		throw std::invalid_argument("Thread count cannot be zero");
		}

		try {
			for (std::size_t i = 0; i < n; ++i) {
				workers.emplace_back(&ThreadPool::workerLoop, this);
			}
		}
		catch (...) {
			{
				std::lock_guard<std::mutex> lock(mtx);
				stopping = true;
			}

			cv.notify_all();

			for (auto& worker : workers) {
				if (worker.joinable()) {
					worker.join();
				}
			}

			throw;
		}
	}

	void enqueue(std::function<void()> task) {
		std::lock_guard<std::mutex> lock(mtx);

		if (stopping) {
			throw std::runtime_error("ThreadPool is stopping");
		}

		tasks.push(std::move(task));
		cv.notify_one();
	}

	void wait() {
		std::unique_lock<std::mutex> lock(mtx);

		finished.wait(lock, [this] {
			return tasks.empty() && activeTasks == 0;
		});

		if (exception) {
			std::rethrow_exception(exception);
		}
	}

	std::size_t size() {
		return workers.size();
	}

	~ThreadPool() {
		{
			std::lock_guard<std::mutex> lock(mtx);
			stopping = true;
		}

		cv.notify_all();

		for (auto& worker : workers) {
			if (worker.joinable()) {
				worker.join();
			}
		}
	}

	ThreadPool(const ThreadPool&) = delete;
	ThreadPool(ThreadPool&&) = delete;

	ThreadPool& operator=(const ThreadPool&) = delete;
	ThreadPool& operator=(ThreadPool&&) = delete;

private:
	void workerLoop() {
		while (true) {
			std::function<void()> task;

			{
				std::unique_lock<std::mutex> lock(mtx);

				cv.wait(lock, [&] {
					return stopping || !tasks.empty();
				});

				if (stopping && tasks.empty()) {
					return;
				}

				if (!tasks.empty()) {
					task = std::move(tasks.front());
					tasks.pop();
					++activeTasks;
				}
			}

			try {
				task();
			} catch (...) {
				std::lock_guard<std::mutex> lock(mtx);

				if (!exception) {
					exception = std::current_exception();
				}
			}

			{
				std::lock_guard<std::mutex> lock(mtx);
				--activeTasks;
			}

			finished.notify_all();
		}


	}

private:
	std::vector<std::thread> workers;
	std::queue<std::function<void()>> tasks;

	std::mutex mtx;
	std::condition_variable cv;

	bool stopping{false};

	std::condition_variable finished;
	std::size_t activeTasks = 0;

	std::exception_ptr exception;
};
