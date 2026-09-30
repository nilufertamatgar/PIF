import pandas as pd

input_csv = "/dapustor/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv"
# output_csv = "/dapustor/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many_target_0.csv"

df = pd.read_csv(input_csv)



print(f"the number count:{df["target"].value_counts()}")