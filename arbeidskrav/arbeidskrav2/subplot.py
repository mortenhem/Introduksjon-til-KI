import numpy as np
import matplotlib.pyplot as plt
import os
from itertools import combinations
import pandas as pd

def create_subplots(df, PATH):
	"""
	Plot all combinations of two columns in a subplot
	Input: 
	df - Pandas dataframe
	PATH - directory to save plots
	"""
	# All columns
	columns = list(df)
	combinations_ = list(combinations(columns, 2))
	number_of_combinations = len(combinations_)

	# Number of columns
	col = 3
	rows_per_figure = 4
	plots_per_figure = rows_per_figure * col

	number_of_figures = -(-number_of_combinations // plots_per_figure)  
	
	combinations_counter = 0
	for figure in range(0, number_of_figures):
		fig, ax = plt.subplots(rows_per_figure, col, figsize=(10, 10))
		ax = ax.flatten()
		
		markers = ["*", "x", "o"]
		colors = ["b", "g", "r", "m", "c"]

		for k in range(0, plots_per_figure):
			x = combinations_[combinations_counter][0]		
			y = combinations_[combinations_counter][1]
			
			ax[k].scatter(df[x], df[y], alpha=0.6, marker=markers[k%len(markers)], color=colors[k%len(colors)])
			ax[k].set_xlabel(x)
			ax[k].set_ylabel(y)
			
			combinations_counter += 1
		
		plt.tight_layout()
		plt.savefig(os.path.join(PATH, f"plot_{combinations_counter}.png"))
		#plt.show()	
	






