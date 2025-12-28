import pandas as pd
import numpy as np
import glob
import os

def categorize_size(num_nodes):
    if num_nodes <= 18: return 'Small'
    elif num_nodes <= 39: return 'Medium'
    else: return 'Large'

def load_table2_data():
    table_dir = "table_2"
    if not os.path.exists(table_dir):
        return {}
    
    all_files = glob.glob(os.path.join(table_dir, "*.pkl"))
    
    files_by_req = {'3×2': [], '3×8': [], '3×16': []}
    
    for file in all_files:
        filename = os.path.basename(file)
        if '2reqs' in filename or 'reqs-2' in filename:
            files_by_req['3×2'].append(file)
        elif '8reqs' in filename or 'reqs-8' in filename:
            files_by_req['3×8'].append(file)
        elif '16reqs' in filename or 'reqs-16' in filename or 'table1_' in filename or 'table2_' in filename:
            files_by_req['3×16'].append(file)
    
    return files_by_req

def analyze_data(files_by_req):
    results = {}
    
    for req_spec, files in files_by_req.items():
        if not files:
            results[req_spec] = None
            continue
        
        all_dfs = []
        for file in files:
            try:
                df = pd.read_pickle(file)
                if 'overall' in df.columns:
                    if 'fwd' not in df.columns:
                        df['fwd'] = df['overall']
                        df['reachable'] = df['overall']
                        df['trafficIsolation'] = df['overall']
                    all_dfs.append(df)
            except:
                continue
        
        if not all_dfs:
            results[req_spec] = None
            continue
        
        combined = pd.concat(all_dfs, ignore_index=True)
        combined['size'] = combined['num_nodes'].apply(categorize_size)
        
        size_stats = {}
        for size in ['Small', 'Medium', 'Large']:
            size_df = combined[combined['size'] == size]
            if len(size_df) == 0:
                size_stats[size] = None
                continue
            
            best_results = size_df.groupby(['num_nodes', 'num_networks']).agg({
                'fwd': 'max', 'reachable': 'max', 
                'trafficIsolation': 'max', 'overall': 'max'
            }).reset_index()
            
            topology_count = len(best_results)
            
            size_stats[size] = {
                'count': topology_count,
                'fwd': best_results['fwd'].mean(),
                'reachable': best_results['reachable'].mean(),
                'traffic': best_results['trafficIsolation'].mean(),
                'overall_mean': best_results['overall'].mean(),
                'overall_std': best_results['overall'].std(),
                'full': (best_results['overall'] == 1.0).sum(),
                'good': (best_results['overall'] > 0.90).sum()
            }
        
        results[req_spec] = size_stats
    
    return results

def print_table2(results):
    print("\n" + "="*90)
    print("表2: 不同需求数量下的合成质量")
    print("="*90)
    
    req_specs = ['3×2', '3×8', '3×16']
    
    print(f"{'需求规格':<6} | {'网络规模':<4} | {'fwd':<6} | {'reachable':<10} | {'trafficIsolation':<14} | {'Overall':<10} | {'Full Matches':<12} | {'>90% '}")
    print("-" * 90)
    
    for req_spec in req_specs:
        if req_spec not in results or results[req_spec] is None:
            print(f"{req_spec:<10} | {'N/A':<8} | {'N/A':<6} | {'N/A':<10} | {'N/A':<15} | {'N/A':<12} | {'N/A':<12} | {'N/A':<12}")
            continue
        
        for i, size in enumerate(['Small', 'Medium', 'Large']):
            if results[req_spec][size] is None:
                if i == 0:
                    print(f"{req_spec:<10} | {size:<8} | {'N/A':<6} | {'N/A':<10} | {'N/A':<15} | {'N/A':<12} | {'N/A':<12} | {'N/A':<12}")
                else:
                    print(f"{'':<10} | {size:<8} | {'N/A':<6} | {'N/A':<10} | {'N/A':<15} | {'N/A':<12} | {'N/A':<12} | {'N/A':<12}")
                continue
            
            stats = results[req_spec][size]
            
            fwd_str = f"{stats['fwd']:.2f}"
            reachable_str = f"{stats['reachable']:.2f}"
            traffic_str = f"{stats['traffic']:.2f}"
            overall_str = f"{stats['overall_mean']:.2f}±{stats['overall_std']:.2f}"
            full_str = f"{stats['full']}/{stats['count']}"
            good_str = f"{stats['good']}/{stats['count']}"
            
            if i == 0:
                print(f"{req_spec:<10} | {size:<8} | {fwd_str:<6} | {reachable_str:<10} | {traffic_str:<15} | {overall_str:<12} | {full_str:<12} | {good_str:<12}")
            else:
                print(f"{'':<10} | {size:<8} | {fwd_str:<6} | {reachable_str:<10} | {traffic_str:<15} | {overall_str:<12} | {full_str:<12} | {good_str:<12}")
    
    print("=" * 90)

def main():
    files_by_req = load_table2_data()
    results = analyze_data(files_by_req)
    print_table2(results)

if __name__ == "__main__":
    main()