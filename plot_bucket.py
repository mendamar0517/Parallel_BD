import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# run: python plot_bucket.py

BASE = Path(__file__).resolve().parent

files = {
    "serial": BASE / "bucket_serial.csv",
    "std": BASE / "bucket_std.csv",
}

def load(files_dict):
    dfs = []
    for impl, path in files_dict.items():
        if path.exists():
            df = pd.read_csv(path)
            if "impl" not in df.columns:
                df["impl"] = impl
            dfs.append(df)
        else:
            print(f"Warning: File not found -> {path}")
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

def get_clean_mean(df):
    results = []
    groups = df.groupby(["impl", "threads", "size"])

    for (impl, threads, size), group in groups:
        times = group["elapsed_ms"].sort_values().values
        n = len(times)

        if n > 5:
            keep_count = max(1, int(n * 0.7))
            valid_times = times[:keep_count]
        else:
            valid_times = times

        avg_time = valid_times.mean()

        results.append({
            "impl": impl,
            "threads": threads,
            "size": size,
            "elapsed_ms": avg_time
        })

    return pd.DataFrame(results)

def build_metrics(df):
    mean_df = get_clean_mean(df)

    serial_df = mean_df[(mean_df["impl"] == "serial") & (mean_df["threads"] == 1)][["size", "elapsed_ms"]]
    serial_df = serial_df.rename(columns={"elapsed_ms": "serial_time"})

    std_df = mean_df[mean_df["impl"] == "std"].copy()
    merged = std_df.merge(serial_df, on="size", how="left")

    merged["speedup"] = merged["serial_time"] / merged["elapsed_ms"]
    merged["efficiency"] = merged["speedup"] / merged["threads"]
    return merged

def plot_speedup(df):
    plt.figure(figsize=(10, 6))

    for size in sorted(df["size"].unique()):
        sub = df[df["size"] == size].sort_values("threads")
        plt.plot(
            sub["threads"],
            sub["speedup"],
            marker="o",
            linewidth=2,
            label=f"{size:,} elements"
        )

    plt.xlabel("Threads")
    plt.ylabel("Speedup")
    plt.title("Bucket Sort (std::thread): Speedup")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("bucket_speedup.png", dpi=200)
    plt.show()

def plot_efficiency(df):
    plt.figure(figsize=(10, 6))

    for size in sorted(df["size"].unique()):
        sub = df[df["size"] == size].sort_values("threads")
        plt.plot(
            sub["threads"],
            sub["efficiency"],
            marker="o",
            linewidth=2,
            label=f"{size:,} elements"
        )

    plt.xlabel("Threads")
    plt.ylabel("Efficiency")
    plt.title("Bucket Sort (std::thread): Efficiency")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("bucket_efficiency.png", dpi=200)
    plt.show()

def plot_execution_time(df):
    plt.figure(figsize=(10, 6))

    for size in sorted(df["size"].unique()):
        sub = df[df["size"] == size].sort_values("threads")
        plt.plot(
            sub["threads"],
            sub["elapsed_ms"],
            marker="o",
            linewidth=2,
            label=f"{size:,} elements"
        )

    plt.xlabel("Threads")
    plt.ylabel("Execution time (ms)")
    plt.title("Bucket Sort (std::thread): Execution Time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("bucket_execution_time.png", dpi=200)
    plt.show()

if __name__ == "__main__":
    df = load(files)

    if df.empty:
        print("No CSV data found.")
    else:
        metrics_df = build_metrics(df)
        print(metrics_df)

        plot_speedup(metrics_df)
        plot_efficiency(metrics_df)
        plot_execution_time(metrics_df)