import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import NewsClassificationSystem


def test_full_workflow():
    print("="*60)
    print("新闻文本自动分类系统 - 完整流程测试")
    print("="*60)
    
    with NewsClassificationSystem(classifier_type='naive_bayes') as system:
        
        print("\n[步骤1] 查看当前语料库统计...")
        stats = system.get_statistics()
        if stats['total'] == 0:
            print("  语料库为空，请先运行 load_sample_data.py 导入示例数据")
            print("  或使用 main.py add 命令添加训练数据")
            return
        
        print(f"  总条数: {stats['total']}")
        for cat, count in stats['by_category'].items():
            print(f"    {cat}: {count} 条")
        
        print("\n[步骤2] 训练模型...")
        results = system.train_from_database()
        print(f"  测试准确率: {results['accuracy']:.4f}")
        
        print("\n[步骤3] 测试分类功能...")
        test_cases = [
            {
                'title': '国务院召开常务会议部署经济工作',
                'content': '国务院总理李克强主持召开国务院常务会议，部署进一步支持小微企业和个体工商户发展的政策措施，确定深入推进跨境电子商务综合试验区建设的措施，加快业态模式创新助力外贸转型升级。'
            },
            {
                'title': 'NBA总决赛湖人队夺冠',
                'content': '北京时间今天上午，2022-2023赛季NBA总决赛第七场比赛在洛杉矶斯台普斯中心结束，洛杉矶湖人队以108-98击败波士顿凯尔特人队，总比分4-3夺得总冠军。詹姆斯荣获总决赛MVP。'
            },
            {
                'title': '人工智能技术取得重大突破',
                'content': '中国科学院自动化研究所今日宣布，其研发的新一代人工智能大模型在多项国际基准测试中取得突破性成绩，在自然语言理解、计算机视觉等多个领域的表现均超越当前国际先进水平。'
            },
            {
                'title': '教育部发布新修订的义务教育课程方案',
                'content': '教育部近日发布新修订的义务教育课程方案和课程标准，明确义务教育培养目标，优化课程设置，完善课程内容，健全育人机制，着力发展学生核心素养，为培养担当民族复兴大任的时代新人奠定基础。'
            }
        ]
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n  测试用例 {i}:")
            print(f"    标题: {test_case['title']}")
            result = system.classify(test_case['content'], title=test_case['title'])
            print(f"    预测类别: {result['category']}")
            print(f"    置信度: {result['confidence']:.2%}")
        
        print("\n[步骤4] 查看分类历史记录...")
        history = system.get_recent_results(limit=5)
        for i, record in enumerate(history, 1):
            print(f"\n  记录 {i}:")
            print(f"    ID: {record['id']}")
            print(f"    预测: {record['predicted_category']} ({record['confidence']:.2%})")
            print(f"    时间: {record['created_at']}")
    
    print("\n" + "="*60)
    print("测试完成！")
    print("="*60)
    print("\n使用提示:")
    print("  1. 导入示例数据: python data/load_sample_data.py")
    print("  2. 训练模型: python main.py train")
    print("  3. 分类新闻: python main.py classify --content '新闻内容'")
    print("  4. 添加语料: python main.py add --category '政治' --content '新闻内容'")
    print("  5. 查看统计: python main.py stats")
    print("  6. 查看历史: python main.py history")


if __name__ == '__main__':
    test_full_workflow()
