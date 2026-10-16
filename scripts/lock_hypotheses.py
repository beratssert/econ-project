"""Write config/hypotheses.lock from the current config/hypotheses.yaml."""

from bist_harness.research.preregistration import load_hypotheses, write_lock

if __name__ == "__main__":
    df = load_hypotheses()
    record = write_lock()
    print(f"locked {len(df)} hypotheses sha256={record['sha256'][:12]} at {record['locked_at']}")
