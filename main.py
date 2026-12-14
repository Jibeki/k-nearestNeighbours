import sys
import pandas as pd
from src.load_data import summarize_events
from src.load_data import summarize_users
from src.load_data import clean_events
from src.preprocess import build_matrix

def main(argv: list[str]) -> int:
    '''if len(argv) < 2:
        print(f"usage: {argv[0]} <file>", file=sys.stderr)
        return 1'''
    #loading data:
    try:
        events = pd.read_csv("data/dataset_event_based.csv")
        users = pd.read_csv("data/dataset_user_based.csv")
    except FileNotFoundError:
        print(f"dataset not found or loaded.", file=sys.stderr)
        return 1
    
    #summarize:
    summarize_events(events)
    summarize_users(users)
    events_clean: pd.DataFrame = clean_events(events)

    #cross-check: both files describe the same users and jobs
    #unique users in the ebents vs the number of rows in the user's table
    print(f"users: {events_clean['userId'].nunique()} vs {users.shape[0]}")
    #unique jobs in the events vs the number of jobs columns in the users table (- 1 because one column is userId).
    print(f"jobs:  {events_clean['jobName'].nunique()} vs {users.shape[1] - 1}")

    #building a matrix table
    print(f"***matrix table is build***")
    matrix_table: pd.DataFrame = build_matrix(events_clean)
    assert matrix_table.shape == (30012, 1168)
    
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))