#!/usr/bin/env python3
"""
TikZ Data Exporter for OODA Analysis
Export analysis results to text files for TikZ/PGFPlots rendering in LaTeX
"""

import numpy as np
import pandas as pd
from pathlib import Path


class TikZDataExporter:
    """Export data in formats suitable for TikZ/PGFPlots"""
    
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def export_boxplot_data(self, data_dict, filename):
        """
        Export boxplot data for TikZ (PGFPlots boxplot prepared format)
        
        Parameters:
        -----------
        data_dict : dict
            {group_name: array_of_values}
        filename : str
            Output filename
        """
        output_file = self.output_dir / filename
        
        with open(output_file, 'w') as f:
            # PGFPlots boxplot prepared format
            f.write("group median q1 q3 lower_whisker upper_whisker\n")
            
            for group_name, values in data_dict.items():
                values = np.array(values)
                values = values[~np.isnan(values)]  # Remove NaN
                
                if len(values) == 0:
                    continue
                
                # Calculate statistics
                median = np.median(values)
                q1 = np.percentile(values, 25)
                q3 = np.percentile(values, 75)
                iqr = q3 - q1
                
                # Whiskers (1.5*IQR rule)
                lower_whisker = q1 - 1.5 * iqr
                upper_whisker = q3 + 1.5 * iqr
                
                # Actual min/max within whiskers
                whisker_min = np.maximum(np.min(values[values >= lower_whisker]), lower_whisker) if np.any(values >= lower_whisker) else lower_whisker
                whisker_max = np.minimum(np.max(values[values <= upper_whisker]), upper_whisker) if np.any(values <= upper_whisker) else upper_whisker
                
                f.write(f"{group_name} {median:.6f} {q1:.6f} {q3:.6f} {whisker_min:.6f} {whisker_max:.6f}\n")
        
        print(f"✓ Exported boxplot data: {output_file}")
        
    def export_violin_data(self, data_dict, filename, n_points=100):
        """
        Export violin plot data (KDE) for TikZ
        
        Parameters:
        -----------
        data_dict : dict
            {group_name: array_of_values}
        filename : str
            Output filename
        n_points : int
            Number of points for KDE curve
        """
        from scipy.stats import gaussian_kde
        
        output_file = self.output_dir / filename
        
        with open(output_file, 'w') as f:
            f.write("% Violin plot data (KDE) for PGFPlots\n")
            f.write("% Format: x y_group1 y_group2 ...\n\n")
            
            kde_data = {}
            x_range = None
            
            for group_name, values in data_dict.items():
                values = np.array(values)
                values = values[~np.isnan(values)]
                
                if len(values) < 3:
                    continue
                
                # Calculate KDE
                kde = gaussian_kde(values)
                
                if x_range is None:
                    x_min, x_max = values.min(), values.max()
                    margin = (x_max - x_min) * 0.1
                    x_range = np.linspace(x_min - margin, x_max + margin, n_points)
                
                y_kde = kde(x_range)
                kde_data[group_name] = y_kde
            
            # Write data
            f.write("x")
            for group_name in kde_data.keys():
                f.write(f" {group_name}")
            f.write("\n")
            
            for i, x in enumerate(x_range):
                f.write(f"{x:.6f}")
                for group_name in kde_data.keys():
                    f.write(f" {kde_data[group_name][i]:.6f}")
                f.write("\n")
        
        print(f"✓ Exported violin plot data: {output_file}")
    
    def export_bar_data(self, labels, values, errors=None, filename=None):
        """
        Export bar chart data for TikZ (PGFPlots compatible format)
        
        Parameters:
        -----------
        labels : list
            Bar labels
        values : list
            Bar values
        errors : list, optional
            Error bars
        filename : str
            Output filename
        """
        output_file = self.output_dir / filename
        
        with open(output_file, 'w') as f:
            # PGFPlots-compatible format with column headers
            if errors is not None:
                f.write("label value error\n")
                for i, label in enumerate(labels):
                    f.write(f"{label} {values[i]:.6f} {errors[i]:.6f}\n")
            else:
                f.write("label value\n")
                for i, label in enumerate(labels):
                    f.write(f"{label} {values[i]:.6f}\n")
        
        print(f"✓ Exported bar chart data: {output_file}")
    
    def export_line_data(self, x_values, y_dict, filename, x_label="x", y_labels=None):
        """
        Export line plot data for TikZ
        
        Parameters:
        -----------
        x_values : array
            X-axis values
        y_dict : dict
            {line_name: y_values}
        filename : str
            Output filename
        x_label : str
            X column label
        y_labels : list, optional
            Y column labels (if None, use dict keys)
        """
        output_file = self.output_dir / filename
        
        with open(output_file, 'w') as f:
            f.write("% Line plot data for PGFPlots\n")
            f.write(f"% Format: {x_label}")
            
            line_names = list(y_dict.keys())
            if y_labels is None:
                y_labels = line_names
            
            for label in y_labels:
                f.write(f" {label}")
            f.write("\n\n")
            
            for i, x in enumerate(x_values):
                f.write(f"{x:.6f}")
                for line_name in line_names:
                    y_val = y_dict[line_name][i]
                    f.write(f" {y_val:.6f}")
                f.write("\n")
        
        print(f"✓ Exported line plot data: {output_file}")
    
    def export_heatmap_data(self, matrix, row_labels, col_labels, filename):
        """
        Export heatmap data for TikZ
        
        Parameters:
        -----------
        matrix : 2D array
            Heatmap values
        row_labels : list
            Row labels
        col_labels : list
            Column labels
        filename : str
            Output filename
        """
        output_file = self.output_dir / filename
        
        with open(output_file, 'w') as f:
            f.write("% Heatmap data for PGFPlots\n")
            f.write("% Format: row col value\n\n")
            
            for i, row_label in enumerate(row_labels):
                for j, col_label in enumerate(col_labels):
                    value = matrix[i, j]
                    f.write(f"{i} {j} {value:.6f}\n")
        
        print(f"✓ Exported heatmap data: {output_file}")
        
        # Also export labels separately
        labels_file = output_file.with_suffix('.labels')
        with open(labels_file, 'w') as f:
            f.write("% Labels for heatmap\n")
            f.write("% Row labels\n")
            for i, label in enumerate(row_labels):
                f.write(f"{i} {label}\n")
            f.write("\n% Column labels\n")
            for j, label in enumerate(col_labels):
                f.write(f"{j} {label}\n")
        
        print(f"✓ Exported heatmap labels: {labels_file}")
    
    def export_time_series(self, time, signals_dict, events=None, filename=None):
        """
        Export time series data with optional event markers
        
        Parameters:
        -----------
        time : array
            Time values
        signals_dict : dict
            {signal_name: signal_values}
        events : array, optional
            Event timestamps
        filename : str
            Output filename
        """
        output_file = self.output_dir / filename
        
        with open(output_file, 'w') as f:
            f.write("% Time series data for PGFPlots\n")
            f.write("% Format: time")
            
            signal_names = list(signals_dict.keys())
            for name in signal_names:
                f.write(f" {name}")
            f.write("\n\n")
            
            for i, t in enumerate(time):
                f.write(f"{t:.6f}")
                for name in signal_names:
                    val = signals_dict[name][i]
                    f.write(f" {val:.6f}")
                f.write("\n")
        
        print(f"✓ Exported time series data: {output_file}")
        
        # Export events separately
        if events is not None:
            events_file = output_file.with_suffix('.events')
            with open(events_file, 'w') as f:
                f.write("% Event timestamps\n")
                for event_time in events:
                    f.write(f"{event_time:.6f}\n")
            print(f"✓ Exported event markers: {events_file}")
    
    def export_scatter_data(self, x, y, labels=None, filename=None):
        """
        Export scatter plot data
        
        Parameters:
        -----------
        x : array
            X values
        y : array
            Y values
        labels : array, optional
            Point labels/categories
        filename : str
            Output filename
        """
        output_file = self.output_dir / filename
        
        with open(output_file, 'w') as f:
            f.write("% Scatter plot data for PGFPlots\n")
            if labels is None:
                f.write("% Format: x y\n\n")
                for i in range(len(x)):
                    f.write(f"{x[i]:.6f} {y[i]:.6f}\n")
            else:
                f.write("% Format: x y label\n\n")
                for i in range(len(x)):
                    f.write(f"{x[i]:.6f} {y[i]:.6f} {labels[i]}\n")
        
        print(f"✓ Exported scatter data: {output_file}")
    
    def export_table_data(self, dataframe, filename, comment=""):
        """
        Export table data (generic CSV export)
        
        Parameters:
        -----------
        dataframe : pd.DataFrame
            Data to export
        filename : str
            Output filename
        comment : str
            Comment to add at the top
        """
        output_file = self.output_dir / filename
        
        with open(output_file, 'w') as f:
            if comment:
                f.write(f"% {comment}\n")
            f.write("% Format: " + " ".join(dataframe.columns) + "\n\n")
            
            # Export as space-separated values
            for _, row in dataframe.iterrows():
                values = " ".join([f"{v:.6f}" if isinstance(v, (int, float)) else str(v) 
                                 for v in row.values])
                f.write(f"{values}\n")
        
        print(f"✓ Exported table data: {output_file}")


if __name__ == "__main__":
    # Test example
    exporter = TikZDataExporter("../outputs/ooda/tikz_data")
    
    # Test boxplot export
    test_data = {
        'Group_A': np.random.normal(0, 1, 100),
        'Group_B': np.random.normal(1, 1.5, 100)
    }
    exporter.export_boxplot_data(test_data, "test_boxplot.txt")
    
    # Test line plot export
    x = np.linspace(0, 10, 100)
    y_data = {
        'Line1': np.sin(x),
        'Line2': np.cos(x)
    }
    exporter.export_line_data(x, y_data, "test_line.txt", x_label="x")
    
    print("\n✅ TikZ data exporter test completed!")
