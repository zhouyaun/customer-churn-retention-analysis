# 数据说明 / Data notes

- 数据集：IBM Telco Customer Churn 公开样本数据（电信客户流失）。
- 来源仓库：https://github.com/IBM/telco-customer-churn-on-icp4d
- 原始 CSV 直链：https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- 许可/引用：来源仓库以 Apache License 2.0 发布；同一数据在 Kaggle（BlastChar, “Telco Customer Churn”，https://www.kaggle.com/datasets/blastchar/telco-customer-churn ）的许可标注为 “Data files © Original Authors”。因此本项目注明出处、链接回源站，且**不在 git 中再分发原始 CSV**；如需再分发或商用，请先确认适用条款。引用时请注明 IBM Sample Data Sets / IBM Telco Customer Churn。
- 规模：7,043 行 × 21 列；目标变量 `Churn`（Yes=最近一个月流失），流失率 26.54%。
- 下载方式：在项目根目录运行 `python src/download_data.py`，文件保存到 `data/raw/Telco-Customer-Churn.csv`（已被 `.gitignore` 忽略）。脚本会校验列名、行数并打印 SHA-256；本项目使用版本 SHA-256 为 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`。
- 可提交的小数据：`outputs/cleaned_sample_200.csv` 是清洗后随机抽取的 200 行样本（已去掉 `customerID`，固定种子 42），仅用于查看字段结构，注明来源同上；全部分析结果见 `outputs/` 下的汇总 CSV 与 `summary.json`。
