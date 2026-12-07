# Distributed Monte Carlo Simulation System

A High-Performance Distributed Processing Application for Large-Scale Monte Carlo Simulation.

## 📌 Project Overview

This project is a high-performance computational system designed to execute large-scale Monte Carlo simulations for investment portfolio risk analysis.

The system demonstrates and compares three different execution approaches:

1. **Sequential Processing** – Executes simulations using a single process.
2. **Multi-Core Processing** – Distributes simulation workloads across multiple CPU processes using Python Multiprocessing.
3. **Distributed Processing** – Distributes computational tasks across multiple workers using Dask Distributed.

The main objective is to evaluate how parallel and distributed computing improve performance when processing millions of independent financial simulations.

The application also provides performance monitoring, visualization, and result comparison to help understand execution efficiency, scalability, and computational overhead.

## 🎯 Project Objectives

- Execute up to 10,000,000 Monte Carlo simulations.
- Analyze investment portfolio risk using multiple financial assets.
- Compare sequential, multi-core, and distributed execution.
- Measure execution time and memory consumption.
- Evaluate speedup and parallel efficiency.
- Study the impact of chunk size and worker count.
- Implement static and dynamic task scheduling.
- Monitor worker utilization and load balancing.
- Demonstrate fault tolerance in distributed execution.
- Visualize performance results and export experimental data.

## ⚙️ Key Features

### 1. Monte Carlo Simulation

The system generates random market scenarios for an investment portfolio containing at least three assets.

For each simulation, the system calculates the resulting portfolio value and return.

The following financial risk metrics are calculated:

- Average Portfolio Return
- Probability of Financial Loss
- Value at Risk (VaR) at the 95% confidence level
- Worst-Case Outcomes
- Average Return of the Worst 1% of Scenarios

### 2. Multiple Execution Modes

**Sequential Execution**

- Runs all simulations in a single process.
- Serves as the baseline for performance comparison.
- Provides reference results for correctness validation.

**Multi-Core Execution**

- Uses Python Multiprocessing.
- Divides simulations into smaller chunks.
- Executes chunks across multiple CPU workers.
- Combines partial results into final statistics.

**Distributed Execution**

- Uses Dask Distributed.
- Distributes computational tasks across multiple workers.
- Collects and combines partial results.
- Supports worker failure detection and task recovery.

### 3. Performance Monitoring

The application monitors:

- Total execution time.
- Task execution time.
- CPU utilization.
- RAM consumption.
- Number of active workers.
- Completed and failed tasks.
- Overall simulation progress.

### 4. Task Scheduling

The system supports two scheduling strategies:

- **Static Scheduling:** Tasks are assigned to workers before execution begins.
- **Dynamic Scheduling:** Workers receive new tasks whenever they become available.

Both approaches can be compared to evaluate their impact on execution performance.

### 5. Load Balancing

The system evaluates workload distribution among workers to identify idle workers and processing bottlenecks.

Worker execution times and task distribution are analyzed to evaluate load balancing performance.

### 6. Fault Tolerance

The distributed execution mode demonstrates fault tolerance by:

- Detecting worker failures.
- Identifying unfinished tasks.
- Rescheduling recoverable tasks.
- Continuing execution using remaining workers.
- Verifying the correctness of final results.

### 7. Data Visualization and Results

The application provides performance analysis through four main visualizations:

1. Execution Time Comparison.
2. Speedup and Parallel Efficiency.
3. Chunk Size Impact on Execution Time.
4. Worker Timeline and Utilization.

Experimental results can also be exported as CSV files for further analysis.

## 🏗️ System Architecture

The application consists of four main components:

| Component | Responsibility |
|---|---|
| Computational Engine | Executes Monte Carlo simulations using the three execution modes. |
| Monitoring Engine | Tracks execution progress, CPU, RAM, and worker activity. |
| Results Engine | Calculates performance metrics and generates visualizations. |
| Graphical User Interface | Allows users to configure experiments, monitor execution, and view results. |

### Execution Workflow

1. Configure simulation parameters.
2. Generate or load simulation data.
3. Select the execution mode.
4. Configure the number of workers and chunk size.
5. Start the simulation.
6. Distribute computational tasks.
7. Collect and combine partial results.
8. Calculate financial risk metrics.
9. Measure and visualize performance.
10. Export experimental results.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computations and random number generation |
| Multiprocessing | Multi-core parallel execution |
| Dask Distributed | Distributed task execution |
| [GUI Framework] | Desktop application interface |
| [Visualization Library] | Charts and performance visualization |
| psutil | CPU and memory monitoring |
| Pandas | Data processing and CSV export |

*The GUI and visualization technologies should be updated to match the actual implementation.*

## 📊 Performance Evaluation

The system evaluates performance using the following metrics:

### Execution Time

Measures the total time required to complete simulations in each execution mode.

### Speedup

Measures how much faster parallel execution is compared to sequential execution.

\[
Speedup(n)=\frac{T_1}{T_n}
\]

Where:
- \(T_1\): Sequential execution time.
- \(T_n\): Execution time using n workers.

### Parallel Efficiency

Measures how effectively the available workers are utilized.

\[
Efficiency(n)=\frac{Speedup(n)}{n}
\]

### Scalability

Evaluates how performance changes as the number of workers and simulations increases.

### Communication Overhead

Estimates the time spent transferring data and collecting results compared to computation time.

### Memory Consumption

Measures peak RAM usage during execution.

## 🧪 Experimental Setup

The system supports experiments with different simulation sizes:

- 100,000 simulations.
- 1,000,000 simulations.
- 10,000,000 simulations.

Experiments can be performed using:

- Different numbers of workers.
- Different chunk sizes.
- Static and dynamic scheduling.
- Sequential, multi-core, and distributed execution.

Each experiment should be repeated at least three times, and average measurements should be reported.

## ✅ Testing and Correctness

Correctness is a critical requirement of this project.

The system validates that:

- All execution modes produce statistically consistent results.
- Random number generators use independent streams.
- No simulation is lost or counted twice.
- Uneven chunk sizes are handled correctly.
- Execution works with one worker and more workers than chunks.
- Final results remain correct after recoverable worker failures.

For reproducibility, random streams should be managed using NumPy SeedSequence, with streams assigned to simulation chunks rather than dependent on worker identity.

## 📂 Project Structure

The following is a suggested repository organization. Adjust file and folder names to match the actual project.

```text
Distributed-Monte-Carlo/
│
├── src/
│   ├── simulation/
│   │   ├── monte_carlo.py
│   │   └── risk_metrics.py
│   │
│   ├── execution/
│   │   ├── sequential.py
│   │   ├── multiprocessing_engine.py
│   │   └── distributed_engine.py
│   │
│   ├── monitoring/
│   │   └── system_monitor.py
│   │
│   ├── results/
│   │   ├── performance.py
│   │   └── visualization.py
│   │
│   └── interface/
│       └── application.py
│
├── data/
├── results/
├── tests/
│
├── requirements.txt
├── README.md
└── main.py
```

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
```

### 2. Navigate to the Project Directory

```bash
cd Distributed-Monte-Carlo
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Running the Application

Run the application using its main entry point:

```bash
python main.py
```

*Replace this command if your actual application uses a different entry point.*

## 📈 Expected Outcomes

The project aims to demonstrate:

- The performance differences between sequential, multi-core, and distributed computing.
- The impact of increasing the number of workers.
- The relationship between chunk size and execution time.
- The importance of task scheduling and load balancing.
- The effect of communication overhead on distributed performance.
- How fault tolerance improves the reliability of distributed computations.

## 👥 Team Members

| No. | Name |
|---|---|
| 1 | [Team Member 1] |
| 2 | [Team Member 2] |
| 3 | [Team Member 3] |
| 4 | [Team Member 4] |
| 5 | [Team Member 5] |

## 🎓 Academic Project

This project was developed as part of the **Distributed Processing** course.

It focuses on applying parallel and distributed computing concepts to large-scale financial simulations and performance evaluation.

---

**Distributed Monte Carlo Simulation System**

*Exploring the Power of Parallel and Distributed Computing.*
