# A-Mem 离线评分核查

运行 audit_evaluation.py，不需要 API key，不调用生成模型，不下载模型。
Python 3.12，已测试 nltk 3.10.4。依赖见 requirements.txt。NLTK 需要已有 punkt/punkt_tab；如缺失，运行 python -m nltk.downloader punkt punkt_tab（仅下载分词资源）。

## 用法
python audit_evaluation.py --answers /绝对路径/answers.jsonl --dataset /绝对路径/locomo10.json --output-dir /绝对路径/review_results

参数支持任意已保存题数和多组对话，不限定20题。category 5 默认参考答案为 Not mentioned in the conversation；仅要核对旧评价方式时使用 --legacy-c5-reference。

## 自动检查
- 答案是否重复；保存的问题、类别、样本ID、参考答案是否与源数据对应。
- 独立重算逐题 F1 和 BLEU-1，与保存指标比较（容差1e-12）。
- 汇总整体及分题型的均值，记录输入和脚本 SHA256、NLTK 版本。
- 从原始对话中提取标注 evidence，检查其原始文字是否完整出现在已保存的 raw_context；统计上下文字符数。
- 出现数据/评分差异时退出码为1；正常为0。

F1 有意沿用原仓库 utils.py 的规则：小写并替换 . , ! ? 后按空白分词，使用不计重复词的集合，F1=2|交集|/(|预测集合|+|参考集合|)。不做数字/日期归一化或停用词过滤。BLEU-1 沿用 NLTK word_tokenize、weights=(1,0,0,0)、method1 平滑和长度惩罚。脚本独立实现，不导入 utils.py，避免其顶层代码加载模型；目前20题重算结果与原保存分数一致。

## 输出
- summary.json：验证结论、分数、分类均值和来源校验值。
- per_question.csv：逐题分数、原分数对照、上下文长度、证据原文匹配数量；末两列留给人工错误标注。
- evidence_checks.csv：每条标注证据的源文字及是否原文匹配。
- review.md：逐题人工审阅工作表。

每次指定一个新的 output-dir，避免覆盖手工填写过的表格。

## 人工分析如何提交
打开 per_question.csv，在 manual_error_type 和 manual_explanation 填写人工结论；配合原始 answers.jsonl 的 raw_context 判断。可以使用：时间换算错误、证据漏检（需核实等价证据）、回答不完整、词面评分局限、数据标注疑点、其他/待确认。每个结论应引用 qa_index 和 evidence_id、解释所见事实。

不能把 literal_text_present=False 自动认定为漏检：上下文可能包含转述、图片描述或其他等价证据。不能把 F1 低直接等同于答案错误。人工语义判断不应伪装成代码自动结论。

例如 QA0：原文说 yesterday，对话时间在答案文件上下文中为2023-05-08，回答仍为yesterday；可人工标注未换算日期。QA12 的 ten years ago 与参考10 years ago 是词面差异。QA5 原始标注证据写 last Saturday，参考却写 Sunday，应标为待核实的参考答案疑点，而不是自动判定模型错误。

example_results 是本次20题的实跑输出，用于核对你的运行结果。原始实验文件不会被脚本修改。该核查不等于完整论文复现，也不计算全部评价指标。
