# test_st_load.py
import sys
sys.path.insert(0, r"E:\大作业\code")
from data_loader import load_st_stocks

st_set = load_st_stocks()
print(f"加载到的ST股票数量: {len(st_set)}")
if len(st_set) > 0:
    print("示例:", list(st_set)[:10])