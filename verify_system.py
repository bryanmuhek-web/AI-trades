# verify_ai_fixes.py

def check_file():
    with open('ai_trade_engine.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    checks = {
        'knowledge_connector import': 'from knowledge_connector import KnowledgeConnector' in content,
        'knowledge_learner import': 'from knowledge_learner import KnowledgeLearner' in content,
        'knowledge_connector init': 'self.knowledge_connector = None' in content,
        'knowledge_learner init': 'self.knowledge_learner = None' in content,
        'enhance_decision method': 'def _enhance_decision_with_knowledge' in content,
        'enhancement called': 'self._enhance_decision_with_knowledge' in content,
        'knowledge_sources in trade': "'knowledge_sources': getattr" in content,
        'record trade outcome': 'self.knowledge_learner.record_trade_outcome' in content,
        'get_knowledge_insights method': 'def get_knowledge_insights' in content
    }
    
    print("🔍 Verifying AI Trade Engine Fixes")
    print("=" * 60)
    
    all_pass = True
    for check_name, passed in checks.items():
        status = "✅" if passed else "❌"
        print(f"{status} {check_name}")
        if not passed:
            all_pass = False
    
    print("\n" + "=" * 60)
    if all_pass:
        print("🎉 ALL CHECKS PASSED! Your fixes are applied.")
        print("\nNow run: python test_complete_system.py")
    else:
        print("⚠️  SOME CHECKS FAILED! Missing fixes.")
        print("\nRe-apply the exact changes above.")
    
    return all_pass

if __name__ == "__main__":
    check_file()