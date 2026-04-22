# -*- coding: utf-8 -*-
"""
Created on Mon Feb 23 18:04:03 2026

@author: sherp
"""

from neuro.loader import load_session

df, channels = load_session("data/test.xlsx")

print("Loaded shape:", df.shape)
print("Detected channels:", channels)
print(df.head())