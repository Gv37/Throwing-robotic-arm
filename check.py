import numpy as np
import os

path = '/home/guruubuntu/Downloads/throw_data.npy'

print("=" * 50)
print("THROW DATA CHECK")
print("=" * 50)

# check file exists
if not os.path.exists(path):
    print(f"ERROR: file not found at {path}")
    exit()

# file size
size_kb = os.path.getsize(path) / 1024
print(f"File size     : {size_kb:.1f} kB")

# load data
data = np.load(path, allow_pickle=True)

# handle both array and dict formats
if isinstance(data, np.ndarray):
    print(f"Data type     : numpy array")
    print(f"Shape         : {data.shape}")
    print(f"Num throws    : {data.shape[0]}")
    print(f"Dtype         : {data.dtype}")
    print(f"\nFirst throw   : {data[0]}")
    print(f"Last throw    : {data[-1]}")

elif isinstance(data, np.lib.npyio.NpzFile) or isinstance(data, dict):
    print(f"Data type     : dict / npz")
    for key in data.keys():
        print(f"  key={key}  shape={data[key].shape}")

else:
    print(f"Data type     : {type(data)}")
    print(f"Value         : {data}")

print("=" * 50)

# safety check
if isinstance(data, np.ndarray) and data.shape[0] >= 1500:
    print("STATUS: 1500+ throws present  DATA SAFE")
elif isinstance(data, np.ndarray) and data.shape[0] < 10:
    print("STATUS: very few throws found  LIKELY OVERWRITTEN")
else:
    print(f"STATUS: {data.shape[0]} throws found  CHECK MANUALLY")

print("=" * 50)