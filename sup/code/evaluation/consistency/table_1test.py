# complete_table1_experiment.py
import subprocess
import os
import pandas as pd
import numpy as np
import glob
import time
import sys
import shutil

def clean_environment():
    """清理环境和缓存文件"""
    print("清理环境...")
    
    # 清理结果文件
    for pattern in ['results-*.pkl', 'table_1/*.pkl']:
        for file in glob.glob(pattern):
            try:
                os.remove(file)
                print(f"删除: {file}")
            except:
                pass
    
    # 清理目录
    if os.path.exists('table_1'):
        try:
            os.rmdir('table_1')
        except:
            pass
    
    # 杀死可能残留的Python进程
    try:
        os.system('taskkill /f /im python.exe 2>nul')
        time.sleep(2)
    except:
        pass

def run_single_experiment(exp_name, model_path, num_shots=1):
    """运行单个实验"""
    print(f"\n{'='*60}")
    print(f"开始实验: {exp_name}")
    print(f"{'='*60}")
    
    # 设置环境变量
    os.environ['EXP_ID'] = f"table1_{exp_name}"
    
    # 构建命令
    if model_path == "random":
        cmd = [
            sys.executable, 'eval_consistency.py', 'random',
            '--num-samples=5',
            '--dataset', './dataset-ported/bgp-qlty-reqs-16',
            '--cpu=1'
        ]
    else:
        cmd = [
            sys.executable, 'eval_consistency.py', model_path,
            '--num-samples=5',
            '--num-shots', str(num_shots),
            '--dataset', './dataset-ported/bgp-qlty-reqs-16',
            '--cpu=1'
        ]
    
    print(f"执行命令: {' '.join(cmd)}")
    
    start_time = time.time()
    
    # 运行实验
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        # 实时输出进度
        line_count = 0
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                line_count += 1
                # 显示关键信息
                if 'Consistency' in output or line_count % 20 == 0:
                    elapsed = time.time() - start_time
                    print(f"[{elapsed:6.1f}s] {output.strip()}")
        
        # 等待完成
        return_code = process.wait()
        elapsed = time.time() - start_time
        
        if return_code == 0 or os.path.exists(f'results-table1_{exp_name}-*.pkl'):
            print(f"✓ {exp_name} 完成! 用时: {elapsed:.1f}秒")
            return True
        else:
            print(f"✗ {exp_name} 失败! 返回码: {return_code}")
            return False
            
    except Exception as e:
        print(f"✗ {exp_name} 异常: {str(e)}")
        return False

def collect_results():
    """收集所有结果到table_1文件夹"""
    print(f"\n{'='*60}")
    print("收集结果...")
    print(f"{'='*60}")
    
    # 创建目录
    if not os.path.exists('table_1'):
        os.makedirs('table_1')
    
    # 移动所有结果文件
    pkl_files = glob.glob('results-*.pkl')
    moved_count = 0
    
    for file in pkl_files:
        try:
            dest = os.path.join('table_1', os.path.basename(file))
            shutil.move(file, dest)
            moved_count += 1
            print(f"移动: {os.path.basename(file)}")
        except Exception as e:
            print(f"移动失败 {file}: {e}")
    
    print(f"已收集 {moved_count} 个结果文件")
    return moved_count

def analyze_results():
    """分析结果并生成表1"""
    print(f"\n{'='*60}")
    print("分析结果...")
    print(f"{'='*60}")
    
    # 实验映射
    experiments = {
        'random': 'Random',
        '1shot': '1-shot',
        '4shot': '4-shot',
        '8shot': '8-shot'
    }
    
    all_results = {}
    
    # 分析每个实验
    for exp_key, exp_name in experiments.items():
        # 查找该实验的所有结果文件
        pattern = os.path.join('table_1', f'results-table1_{exp_key}*.pkl')
        exp_files = glob.glob(pattern)
        
        if not exp_files:
            print(f"未找到 {exp_name} 的结果文件")
            continue
        
        print(f"\n分析 {exp_name}:")
        
        # 读取并合并所有文件
        dfs = []
        for file in exp_files:
            try:
                df = pd.read_pickle(file)
                dfs.append(df)
                print(f"  {os.path.basename(file)}: {len(df)} 行")
            except Exception as e:
                print(f"  读取失败 {file}: {e}")
        
        if not dfs:
            print("  无有效数据")
            continue
        
        # 合并数据
        combined_df = pd.concat(dfs, ignore_index=True)
        
        # 分类函数
        def get_size(nodes):
            if nodes <= 18: return 'Small'
            elif nodes <= 39: return 'Medium'
            else: return 'Large'
        
        # 获取每个拓扑的最佳结果
        best_results = combined_df.groupby(['num_nodes', 'num_networks'])['overall'].max().reset_index()
        best_results['size'] = best_results['num_nodes'].apply(get_size)
        
        print(f"  唯一拓扑数: {len(best_results)}")
        
        # 计算统计
        stats = {}
        for size in ['Small', 'Medium', 'Large']:
            group = best_results[best_results['size'] == size]
            count = len(group)
            
            if count > 0:
                mean_val = group['overall'].mean()
                std_val = group['overall'].std()
                
                stats[size] = {
                    'mean': mean_val,
                    'std': std_val,
                    'count': count
                }
                
                print(f"  {size}: {count}个网络, {mean_val:.3f}±{std_val:.3f}")
            else:
                stats[size] = {
                    'mean': np.nan,
                    'std': np.nan,
                    'count': 0
                }
        
        all_results[exp_key] = stats
    
    return all_results, experiments

def print_final_table(all_results, experiments):
    """打印最终的表1"""
    print(f"\n{'='*80}")
    print("表1: 多轮采样效果对比")
    print("Network configuration synthesis with 3×16 BGP/OSPF requirements")
    print("="*80)
    
    # 表头
    header = f"{'Network Size':<12} | "
    for exp_key in ['random', '1shot', '4shot', '8shot']:
        if exp_key in experiments:
            header += f"{experiments[exp_key]:<12} | "
    print(header)
    print("-" * 80)
    
    # 数据行
    for size in ['Small', 'Medium', 'Large']:
        row = f"{size:<12} | "
        
        for exp_key in ['random', '1shot', '4shot', '8shot']:
            if exp_key in all_results and size in all_results[exp_key]:
                stats = all_results[exp_key][size]
                if stats['count'] > 0 and not np.isnan(stats['mean']):
                    value = f"{stats['mean']:.2f}±{stats['std']:.2f}"
                    row += f"{value:<12} | "
                else:
                    row += f"{'N/A':<12} | "
            else:
                row += f"{'N/A':<12} | "
        
        print(row)
    
    print("=" * 80)
    
    # 详细统计
    print("\n详细统计:")
    for exp_key in ['random', '1shot', '4shot', '8shot']:
        if exp_key in all_results:
            total = sum(all_results[exp_key][s]['count'] for s in ['Small', 'Medium', 'Large'])
            print(f"\n{experiments[exp_key]}: {total}/24 个网络")
            for size in ['Small', 'Medium', 'Large']:
                stats = all_results[exp_key][size]
                if stats['count'] > 0:
                    print(f"  {size}: {stats['count']}个, {stats['mean']:.3f}±{stats['std']:.3f}")

def main():
    """主函数"""
    print("="*80)
    print("完整复现表1实验")
    print("="*80)
    
    # 确保在正确目录
    current_dir = os.getcwd()
    print(f"当前目录: {current_dir}")
    
    # 检查必要文件
    required_files = ['eval_consistency.py', 'dataset-ported/bgp-qlty-reqs-16']
    for file in required_files:
        if not os.path.exists(file):
            print(f"错误: 缺少文件 {file}")
            return
    
    # 清理环境
    #clean_environment()
    
    # 实验配置
    experiments = [
        ("random", "random", 1, "Random Baseline"),
        ("1shot", "../../trained-model/bgp-64-pred-6layers-model-epoch2800.pt", 1, "1-shot Sampling"),
        ("4shot", "../../trained-model/bgp-64-pred-6layers-model-epoch2800.pt", 4, "4-shot Sampling"),
        ("8shot", "../../trained-model/bgp-64-pred-6layers-model-epoch2800.pt", 8, "8-shot Sampling")
    ]
    
    # 运行所有实验
    print(f"\n开始运行 {len(experiments)} 个实验...")
    
    success_count = 0
    for exp_name, model_path, num_shots, description in experiments:
        print(f"\n[{success_count + 1}/{len(experiments)}] {description}")
        if run_single_experiment(exp_name, model_path, num_shots):
            success_count += 1
        else:
            print(f"警告: {description} 运行失败，但继续下一个实验")
    
    print(f"\n{'='*60}")
    print(f"实验完成: {success_count}/{len(experiments)} 成功")
    print(f"{'='*60}")
    
    # 收集结果
    collect_results()
    
    # 分析并打印结果
    all_results, experiments_map = analyze_results()
    print_final_table(all_results, experiments_map)
    
    print(f"\n{'='*80}")
    print("表1复现完成!")
    print(f"{'='*80}")

if __name__ == "__main__":
    # 确保在正确目录运行
    expected_dir = r"D:\Desktop\Graduation project\10848_learning_to_configure_computer-Supplementary Material\sup\code\evaluation\consistency"
    
    if os.getcwd() != expected_dir:
        print(f"切换到正确目录: {expected_dir}")
        os.chdir(expected_dir)
    
    main()