import pandas as pd
import numpy as np
import sys
from src.summarize_data import clean_events
from src.preprocess import build_matrix, remove_nan, split_events

#load → clean → split → build matrix → recode.
#tuple because i am returning several dataframes
def prepare_data(seed: int = 42) -> tuple:
    try:
        events = pd.read_csv("data/dataset_event_based.csv")
        users = pd.read_csv("data/dataset_user_based.csv")
    except FileNotFoundError:
        print("dataset not found or loaded.", file=sys.stderr)
        return 1

    #only duplicates removed
    events_clean: pd.DataFrame = clean_events(events)
    train, test = split_events(events_clean, seed=seed)

    #building a matrix table
    matrix_table: pd.DataFrame = build_matrix(train)
    #assert matrix_table.shape[0] == 30012
    recoded: pd.DataFrame = remove_nan(matrix_table)
    #print("NaN removed from matrix_table")

    return test, matrix_table, recoded