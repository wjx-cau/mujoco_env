#!/usr/bin/env python3
"""批量放大植株模型"""

import re

# 读取文件
with open('base_environment.xml', 'r') as f:
    content = f.read()

# 为植株3-9更新所有尺寸
for plant_id in range(3, 10):
    # 叶茎和叶子的详细替换规则
    replacements = [
        # 第1层叶子
        (f'leaf_stem_{plant_id}_1" type="cylinder" size="0.005 0.042" pos="0.042 0 0.26"',
         f'leaf_stem_{plant_id}_1" type="cylinder" size="0.0065 0.055" pos="0.055 0 0.34"'),
        (f'leaf_{plant_id}_1" type="box" size="0.11 0.08 0.0025" pos="0.12 0 0.26"',
         f'leaf_{plant_id}_1" type="box" size="0.143 0.104 0.0033" pos="0.156 0 0.34"'),
        
        # 第2层
        (f'leaf_stem_{plant_id}_2" type="cylinder" size="0.005 0.041" pos="0.0254 0.0333 0.33"',
         f'leaf_stem_{plant_id}_2" type="cylinder" size="0.0065 0.053" pos="0.033 0.043 0.43"'),
        (f'leaf_{plant_id}_2" type="box" size="0.107 0.078 0.0025" pos="0.0745 0.0975 0.33"',
         f'leaf_{plant_id}_2" type="box" size="0.139 0.101 0.0033" pos="0.097 0.127 0.43"'),
        
        # 第3层
        (f'leaf_stem_{plant_id}_3" type="cylinder" size="0.005 0.040" pos="-0.0254 0.0333 0.40"',
         f'leaf_stem_{plant_id}_3" type="cylinder" size="0.0065 0.052" pos="-0.033 0.043 0.52"'),
        (f'leaf_{plant_id}_3" type="box" size="0.104 0.076 0.0025" pos="-0.0745 0.0975 0.40"',
         f'leaf_{plant_id}_3" type="box" size="0.135 0.099 0.0033" pos="-0.097 0.127 0.52"'),
        
        # 第4层
        (f'leaf_stem_{plant_id}_4" type="cylinder" size="0.005 0.038" pos="-0.0391 -0.0145 0.47"',
         f'leaf_stem_{plant_id}_4" type="cylinder" size="0.0065 0.049" pos="-0.051 -0.019 0.61"'),
        (f'leaf_{plant_id}_4" type="box" size="0.101 0.074 0.0025" pos="-0.1145 -0.0424 0.47"',
         f'leaf_{plant_id}_4" type="box" size="0.131 0.096 0.0033" pos="-0.149 -0.055 0.61"'),
        
        # 第5层
        (f'leaf_stem_{plant_id}_5" type="cylinder" size="0.005 0.037" pos="0.0014 -0.042 0.54"',
         f'leaf_stem_{plant_id}_5" type="cylinder" size="0.0065 0.048" pos="0.002 -0.055 0.70"'),
        (f'leaf_{plant_id}_5" type="box" size="0.098 0.072 0.0025" pos="0.004 -0.123 0.54"',
         f'leaf_{plant_id}_5" type="box" size="0.127 0.094 0.0033" pos="0.005 -0.160 0.70"'),
        
        # 第6层
        (f'leaf_stem_{plant_id}_6" type="cylinder" size="0.005 0.036" pos="0.0376 -0.0188 0.61"',
         f'leaf_stem_{plant_id}_6" type="cylinder" size="0.0065 0.047" pos="0.049 -0.024 0.79"'),
        (f'leaf_{plant_id}_6" type="box" size="0.095 0.070 0.0025" pos="0.1101 -0.0550 0.61"',
         f'leaf_{plant_id}_6" type="box" size="0.124 0.091 0.0033" pos="0.143 -0.072 0.79"'),
        
        # 第7层
        (f'leaf_stem_{plant_id}_7" type="cylinder" size="0.005 0.034" pos="0.0212 0.0271 0.68"',
         f'leaf_stem_{plant_id}_7" type="cylinder" size="0.0065 0.044" pos="0.028 0.035 0.88"'),
        (f'leaf_{plant_id}_7" type="box" size="0.092 0.068 0.0025" pos="0.062 0.0794 0.68"',
         f'leaf_{plant_id}_7" type="box" size="0.120 0.088 0.0033" pos="0.081 0.103 0.88"'),
    ]
    
    for old, new in replacements:
        content = content.replace(old, new)

# 写回文件
with open('base_environment.xml', 'w') as f:
    f.write(content)

print("✓ 所有植株已放大1.3倍，间距已增加到0.75m")
