import pandas as pd
import numpy as np
import os
from config import *


def parse_time(s):
    """解析时间字符串，处理引号、等号和异常数据"""
    try:
        s = str(s).strip()
        # 处理 ="10:54:18.870" 格式
        if s.startswith('="') or s.startswith("="):
            s = s.strip('="').strip('"').strip("'")
        elif s.startswith('='):
            s = s[1:].strip('"').strip("'")

        # 解析时间
        parts = s.split(':')
        if len(parts) != 3:
            print(f"  时间格式错误（不是HH:MM:SS.ms）：{s}")
            return -1

        h, m, rest = parts
        h, m = int(h), int(m)

        # 【修复】放宽异常判断条件，只检查明显错误（如负数或超大值）
        if h < 0 or h > 23 or m < 0 or m > 59:
            print(f"  时间值异常：{s}")
            return -1

        # 处理秒和毫秒
        if '.' in rest:
            s_sec, ms = rest.split('.')
            ms = int(ms.ljust(3, '0')[:3])  # 确保毫秒是3位
        else:
            s_sec = rest
            ms = 0

        total_sec = h * 3600 + m * 60 + int(s_sec) + ms / 1000
        return total_sec

    except Exception as e:
        print(f"  时间解析错误：{s}, {e}")
        return -1


def inspect_and_rename_columns(df, data_type):
    """检查并重命名列，处理各种可能的列名变体"""
    print(f"\n  {data_type} 原始列名: {list(df.columns)}")

    # 定义可能的列名映射（处理有空格和无空格的情况）
    column_mappings = {
        'imu': {
            '加速度 X': 'accel_x', '加速度X': 'accel_x', 'accel_x': 'accel_x',
            '加速度 Y': 'accel_y', '加速度Y': 'accel_y', 'accel_y': 'accel_y',
            '加速度 Z': 'accel_z', '加速度Z': 'accel_z', 'accel_z': 'accel_z',
            '陀螺仪 X': 'gyro_x', '陀螺仪X': 'gyro_x', 'gyro_x': 'gyro_x',
            '陀螺仪 Y': 'gyro_y', '陀螺仪Y': 'gyro_y', 'gyro_y': 'gyro_y',
            '陀螺仪 Z': 'gyro_z', '陀螺仪Z': 'gyro_z', 'gyro_z': 'gyro_z',
            '磁力计 X': 'mag_x', '磁力计X': 'mag_x', 'mag_x': 'mag_x',
            '磁力计 Y': 'mag_y', '磁力计Y': 'mag_y', 'mag_y': 'mag_y',
            '磁力计 Z': 'mag_z', '磁力计Z': 'mag_z', 'mag_z': 'mag_z',
        },
        'gps': {
            'parentGPS 纬度': 'gps_lat', 'parentGPS纬度': 'gps_lat', 'gps_lat': 'gps_lat',
            'parentGPS 经度': 'gps_lon', 'parentGPS经度': 'gps_lon', 'gps_lon': 'gps_lon',
            'parentGPS 精度 (m)': 'gps_accuracy', 'parentGPS精度(m)': 'gps_accuracy',
            'parentGPS精度': 'gps_accuracy', 'gps_accuracy': 'gps_accuracy',
        },
        'compass': {
            'parentCompass 方位角 (度)': 'heading', 'parentCompass方位角(度)': 'heading',
            'parentCompass方位角': 'heading', 'heading': 'heading',
        },
        'rssi': {
            'parent->childRSSI': 'rssi', 'RSSI': 'rssi', 'rssi': 'rssi',
        },
        'child_gps': {
            'childGPS 纬度': 'gps_lat_child', 'childGPS纬度': 'gps_lat_child', 'gps_lat_child': 'gps_lat_child',
            'childGPS 经度': 'gps_lon_child', 'childGPS经度': 'gps_lon_child', 'gps_lon_child': 'gps_lon_child',
        }
    }

    mapping = column_mappings.get(data_type, {})
    rename_dict = {}

    for old_col in df.columns:
        if old_col in mapping:
            rename_dict[old_col] = mapping[old_col]
        elif old_col.strip() in mapping:  # 尝试去除空格后匹配
            rename_dict[old_col] = mapping[old_col.strip()]

    if rename_dict:
        df = df.rename(columns=rename_dict)
        print(f"  重命名: {rename_dict}")

    # 检查是否还有未识别的列
    unrecognized = [c for c in df.columns if c not in mapping.values() and c != '时间']
    if unrecognized:
        print(f"  【警告】未识别的列: {unrecognized}")

    return df


def remove_duplicate_times(df, time_col='时间'):
    """删除重复时间戳的数据，对重复时间戳取平均值"""
    if time_col not in df.columns:
        print(f"  警告：没有时间列 '{time_col}'")
        return df

    duplicate_count = df[time_col].duplicated().sum()
    if duplicate_count > 0:
        print(f"  发现 {duplicate_count} 个重复时间戳，正在进行聚合处理...")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if time_col in numeric_cols:
            numeric_cols.remove(time_col)

        agg_dict = {}
        for col in df.columns:
            if col == time_col:
                continue
            elif col in numeric_cols:
                agg_dict[col] = 'mean'
            else:
                agg_dict[col] = 'first'

        df_agg = df.groupby(time_col, as_index=False).agg(agg_dict)
        print(f"  聚合后行数：{len(df_agg)} (原始：{len(df)})")
        return df_agg
    return df


def merge_sensor_data(uwb_distance_value=None, uwb_distance_file=None):
    """合并传感器数据"""

    output_dir = RAW_DATA_PATH
    os.makedirs(output_dir, exist_ok=True)

    # 1. 读取所有数据文件（先不转换时间，看看原始数据）
    print("正在读取传感器数据文件...")

    # 【修复】先读取原始数据检查列名
    imu_raw = pd.read_csv('./csvdata/parentimu20260307_105540.csv')
    gps_raw = pd.read_csv('./csvdata/parentgps20260307_105540.csv')
    compass_raw = pd.read_csv('./csvdata/parentcompass20260307_105540.csv')
    rssi_raw = pd.read_csv('./csvdata/parent-_childrssi20260307_105540.csv')
    child_gps_raw = pd.read_csv('./csvdata/childgps20260307_105540.csv')

    print("\n原始数据形状:")
    print(f"  IMU: {imu_raw.shape}, 列名: {list(imu_raw.columns)}")
    print(f"  GPS: {gps_raw.shape}, 列名: {list(gps_raw.columns)}")
    print(f"  Compass: {compass_raw.shape}, 列名: {list(compass_raw.columns)}")
    print(f"  RSSI: {rssi_raw.shape}, 列名: {list(rssi_raw.columns)}")
    print(f"  Child GPS: {child_gps_raw.shape}, 列名: {list(child_gps_raw.columns)}")

    # 显示前几行原始数据
    print("\nIMU 前3行原始数据:")
    print(imu_raw.head(3))

    # 2. 解析时间并检查
    print("\n解析时间...")
    for name, df in [('IMU', imu_raw), ('GPS', gps_raw), ('Compass', compass_raw),
                     ('RSSI', rssi_raw), ('Child GPS', child_gps_raw)]:
        df['时间'] = df.iloc[:, 0].apply(parse_time)  # 假设第一列是时间
        valid_times = (df['时间'] >= 0).sum()
        print(f"  {name}: 有效时间 {valid_times}/{len(df)}")

    # 3. 重命名列（使用灵活的映射）
    imu_data = inspect_and_rename_columns(imu_raw, 'imu')
    gps_data = inspect_and_rename_columns(gps_raw, 'gps')
    compass_data = inspect_and_rename_columns(compass_raw, 'compass')
    rssi_data = inspect_and_rename_columns(rssi_raw, 'rssi')
    child_gps_data = inspect_and_rename_columns(child_gps_raw, 'child_gps')

    # 4. 删除异常时间数据
    print("\n正在清理异常时间数据...")
    for name, df in [('IMU', imu_data), ('GPS', gps_data), ('Compass', compass_data),
                     ('RSSI', rssi_data), ('Child GPS', child_gps_data)]:
        original_len = len(df)
        df = df[df['时间'] >= 0].reset_index(drop=True)
        removed = original_len - len(df)
        if removed > 0:
            print(f"  {name}: 删除了 {removed} 行异常时间数据")
        # 更新引用
        if name == 'IMU':
            imu_data = df
        elif name == 'GPS':
            gps_data = df
        elif name == 'Compass':
            compass_data = df
        elif name == 'RSSI':
            rssi_data = df
        elif name == 'Child GPS':
            child_gps_data = df

    # 5. 处理重复时间戳
    print("\n正在检查并处理重复时间戳...")
    imu_data = remove_duplicate_times(imu_data)
    gps_data = remove_duplicate_times(gps_data)
    compass_data = remove_duplicate_times(compass_data)
    rssi_data = remove_duplicate_times(rssi_data)
    child_gps_data = remove_duplicate_times(child_gps_data)

    # 6. 打印各数据源的时间范围
    print("\n" + "=" * 60)
    print("各数据源时间范围检查:")
    print("=" * 60)
    for name, df in [('IMU', imu_data), ('GPS', gps_data), ('Compass', compass_data),
                     ('RSSI', rssi_data), ('Child GPS', child_gps_data)]:
        if len(df) > 0:
            min_t = df['时间'].min()
            max_t = df['时间'].max()

            def sec_to_str(sec):
                h = int(sec // 3600)
                m = int((sec % 3600) // 60)
                s = int(sec % 60)
                ms = int((sec % 1) * 1000)
                return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

            print(f"  {name}: {len(df)} 行，[{sec_to_str(min_t)} ~ {sec_to_str(max_t)}]")
    print("=" * 60)

    # 7. 以 RSSI 时间戳为基准
    print(f"\nRSSI 数据行数：{len(rssi_data)}")
    rssi_times = rssi_data['时间'].sort_values().values.astype(np.float64)
    print(f"RSSI 时间范围：[{rssi_times.min():.3f} ~ {rssi_times.max():.3f}] 秒")

    # 8. 使用 merge_asof 进行时间对齐
    print("\n正在对齐传感器数据...")

    # 确保时间列排序
    imu_data = imu_data.sort_values('时间').reset_index(drop=True)
    gps_data = gps_data.sort_values('时间').reset_index(drop=True)
    compass_data = compass_data.sort_values('时间').reset_index(drop=True)
    child_gps_data = child_gps_data.sort_values('时间').reset_index(drop=True)
    rssi_data = rssi_data.sort_values('时间').reset_index(drop=True)

    # 创建基准 DataFrame
    merged = pd.DataFrame({'时间': rssi_times})

    # 【关键修复】设置容差，避免匹配到太远的数据
    tolerance = 1.0  # 1秒的容差

    def safe_merge_asof(left, right, on, tolerance=None):
        """安全的 merge_asof，检查列是否存在"""
        if right is None or len(right) == 0:
            print(f"  警告：右表为空，跳过")
            return left

        # 检查要合并的列
        merge_cols = [c for c in right.columns if c != on]
        if not merge_cols:
            print(f"  警告：没有可合并的列")
            return left

        print(f"  合并列: {merge_cols}")

        # 只选择需要的列，避免重复
        right_subset = right[[on] + merge_cols].copy()

        result = pd.merge_asof(
            left, right_subset,
            on=on,
            direction='nearest',
            tolerance=tolerance
        )
        return result

    print("  对齐 IMU 数据...")
    merged = safe_merge_asof(merged, imu_data, '时间', tolerance)

    print("  对齐 GPS 数据...")
    merged = safe_merge_asof(merged, gps_data, '时间', tolerance)

    print("  对齐 Compass 数据...")
    merged = safe_merge_asof(merged, compass_data, '时间', tolerance)

    print("  对齐 Child GPS 数据...")
    merged = safe_merge_asof(merged, child_gps_data, '时间', tolerance)

    # 添加 RSSI 数据
    print("  添加 RSSI 数据...")
    merged = pd.merge_asof(
        merged, rssi_data[['时间', 'rssi']],
        on='时间',
        direction='nearest',
        tolerance=tolerance
    )

    # 打印 NaN 统计
    print("\n对齐后各列 NaN 统计:")
    for col in merged.columns:
        if col != '时间':
            nan_cnt = merged[col].isna().sum()
            nan_pct = nan_cnt / len(merged) * 100
            print(f"  {col}: {nan_cnt} ({nan_pct:.1f}%)")

    # 9. 处理 UWB 距离
    if uwb_distance_file is not None and os.path.exists(uwb_distance_file):
        print(f"\n正在从文件读取 UWB 距离：{uwb_distance_file}")

        file_ext = os.path.splitext(uwb_distance_file)[1].lower()
        uwb_data = None

        if file_ext in ['.xlsx', '.xls']:
            try:
                uwb_data = pd.read_excel(uwb_distance_file, engine='openpyxl')
                print("  使用 openpyxl 引擎读取成功")
            except Exception as e1:
                try:
                    uwb_data = pd.read_excel(uwb_distance_file, engine='xlrd')
                    print("  使用 xlrd 引擎读取成功")
                except Exception as e2:
                    print(f"  Excel 读取失败：{e1}")
                    raise
        else:
            uwb_data = pd.read_csv(uwb_distance_file)
            print("  作为 CSV 文件读取成功")

        print(f"  UWB 文件列名：{list(uwb_data.columns)}")
        print(f"  UWB 文件行数：{len(uwb_data)}")

        time_col = uwb_data.columns[0]
        distance_col = uwb_data.columns[1]
        print(f"  时间列：'{time_col}', 距离列：'{distance_col}'")

        # 解析时间
        print("  正在解析 UWB 时间列...")
        uwb_data[time_col] = uwb_data[time_col].apply(parse_time)

        # 删除异常时间
        uwb_data = uwb_data[uwb_data[time_col] >= 0].reset_index(drop=True)

        print(f"  UWB 时间范围：[{uwb_data[time_col].min():.3f} ~ {uwb_data[time_col].max():.3f}] 秒")

        # 去重
        uwb_data = remove_duplicate_times(uwb_data, time_col)

        # 对齐 UWB 数据
        uwb_data = uwb_data.sort_values(time_col)
        uwb_for_merge = uwb_data[[time_col, distance_col]].rename(
            columns={time_col: '时间', distance_col: 'uwb_distance'})
        merged = pd.merge_asof(
            merged, uwb_for_merge,
            on='时间',
            direction='nearest',
            tolerance=tolerance
        )

        print("  UWB 数据合并成功")

    else:
        if uwb_distance_value is not None:
            print(f"使用手动设置的 UWB 距离值：{uwb_distance_value}")
            merged['uwb_distance'] = uwb_distance_value
        else:
            print("未提供 UWB 距离，设置为 NaN")
            merged['uwb_distance'] = np.nan

    # 10. 清理空值（只删除全 NaN 的行，但保留时间和rssi）
    print("\n正在检查空值数据...")
    original_rows = len(merged)
    # 【修复】只检查传感器数据列是否全为NaN，保留时间和rssi
    sensor_cols = [c for c in merged.columns if c not in ['时间', 'time', 'rssi']]
    if sensor_cols:
        merged = merged.dropna(subset=sensor_cols, how='all')
    removed_rows = original_rows - len(merged)
    print(f"删除了 {removed_rows} 行传感器数据全为空值的数据")

    # 11. 格式化时间
    def format_time(total_seconds):
        try:
            hours = int(total_seconds // 3600)
            minutes = int((total_seconds % 3600) // 60)
            seconds = int(total_seconds % 60)
            milliseconds = int(round((total_seconds % 1) * 1000))
            if milliseconds >= 1000:
                seconds += 1
                milliseconds = 0
            if seconds >= 60:
                minutes += 1
                seconds = 0
            if minutes >= 60:
                hours += 1
                minutes = 0
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
        except:
            return "00:00:00.000"

    merged['time'] = merged['时间'].apply(format_time)

    # 12. 重排列顺序
    columns_order = [
        'time', 'rssi', 'accel_x', 'accel_y', 'accel_z',
        'gyro_x', 'gyro_y', 'gyro_z', 'mag_x', 'mag_y', 'mag_z',
        'heading', 'gps_lat', 'gps_lon', 'gps_accuracy',
        'gps_lat_child', 'gps_lon_child', 'uwb_distance'
    ]

    for col in columns_order:
        if col not in merged.columns:
            merged[col] = np.nan

    # 确保只保留存在的列
    final_columns = [c for c in columns_order if c in merged.columns]
    merged = merged[final_columns]

    # 13. 保存
    output_path = os.path.join(output_dir, 'merged_sensor_data.csv')
    merged.to_csv(output_path, index=False, encoding='utf-8-sig')

    print("\n" + "=" * 50)
    print("数据合并完成!")
    print("=" * 50)
    print(f"输出文件：{output_path}")
    print(f"最终数据行数：{len(merged)}")
    print(f"最终数据列数：{len(merged.columns)}")
    print(f"列名: {list(merged.columns)}")
    print("\n前 5 行数据预览:")
    print(merged.head())
    print("\n数据统计信息:")
    print(merged.describe())

    return merged


if __name__ == "__main__":
    merge_sensor_data(None, './csvdata/distance.xlsx')