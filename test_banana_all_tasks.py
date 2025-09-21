#!/usr/bin/env python3
import os
import time
from agisdk import REAL
from banana_agent import BananaAgentArgs

# Set API keys
# Set your API keys as environment variables
# os.environ["GOOGLE_API_KEY"] = "your-gemini-api-key-here"
# os.environ["OPENAI_API_KEY"] = "your-openai-api-key-here"

def test_banana_on_all_task_types():
    """
    Test Banana Agent (smart routing) on all available task types and provide a summary.
    """
    print("🍌 Starting Banana Agent test on ALL task types...")
    print("This smart agent will route tasks to the best model:")
    print("  • Gemini 2.5 Pro: DashDish, Udriver, Omnizon, Staynb, NetworkIn")
    print("  • OpenAI O3: GoCalendar, OpenDining, GoMail, Zilloft, TopWork, FlyUnified, Marrisuite")
    print("=" * 80)
    
    # All available task types ordered by performance (highest to lowest)
    task_types = [
        "udriver",      # 63.64% success rate -> Gemini
        "omnizon",      # 60% success rate -> Gemini
        "dashdish",     # 54.55% success rate -> Gemini
        "gomail",       # 50% success rate -> OpenAI
        "networkin",    # 50% success rate -> Gemini
        "staynb",       # 33.33% success rate -> Gemini
        "gocalendar",   # 30% success rate -> OpenAI
        "opendining",   # 30% success rate -> OpenAI
        "zilloft",      # 30% success rate -> OpenAI
        "flyunified",   # 14.29% success rate -> OpenAI
        "topwork",      # 11.11% success rate -> OpenAI
        "marrisuite"    # 0% success rate -> OpenAI
    ]
    
    # Create banana agent arguments
    agent_args = BananaAgentArgs(
        # Model routing configuration
        use_gemini_for=["dashdish", "udriver", "omnizon", "staynb", "networkin"],
        use_openai_for=["gocalendar", "opendining", "gomail", "zilloft", "topwork", "flyunified", "marrisuite"],
        
        # Gemini settings
        gemini_model="gemini-2.5-pro",
        gemini_api_key=os.environ["GOOGLE_API_KEY"],
        
        # OpenAI settings
        openai_model="o3",
        openai_api_key=os.environ["OPENAI_API_KEY"],
        thinking_budget=2000,
        
        # Common settings
        chat_mode=False,
        demo_mode="off",
        use_html=False,
        use_axtree=True,
        use_screenshot=True,
        system_message_handling="separate"
    )
    
    results = {}
    successful_tasks = []
    failed_tasks = []
    gemini_tasks = []
    openai_tasks = []
    
    for task_type in task_types:
        # Determine which model will be used
        if task_type in agent_args.use_gemini_for:
            model_info = f"Gemini 2.5 Pro"
            gemini_tasks.append(task_type)
        else:
            model_info = f"OpenAI O3"
            openai_tasks.append(task_type)
            
        print(f"\n🍌 Testing {task_type.upper()} tasks with {model_info}...")
        print("-" * 50)
        
        try:
            # Create harness for this task type
            harness = REAL.harness(
                agentargs=agent_args,
                task_type=task_type,
                headless=True,
                max_steps=25,
                use_axtree=True,
                use_screenshot=True,
                num_workers=8
            )
            
            start_time = time.time()
            result = harness.run()
            end_time = time.time()
            
            # Process results and print immediately
            if hasattr(result, 'results') and result.results:
                task_results = result.results
                total_tasks = len(task_results)
                successful_count = sum(1 for r in task_results if r.reward > 0)
                success_rate = (successful_count / total_tasks) * 100 if total_tasks > 0 else 0
                
                results[task_type] = {
                    'total': total_tasks,
                    'successful': successful_count,
                    'failed': total_tasks - successful_count,
                    'success_rate': success_rate,
                    'time': end_time - start_time,
                    'model': model_info
                }
                
                # Print results immediately
                if success_rate > 0:
                    successful_tasks.append(task_type)
                    print(f"✅ {task_type.upper()}: {successful_count}/{total_tasks} tasks passed ({success_rate:.1f}%) - {model_info} - COMPLETED in {end_time - start_time:.1f}s")
                else:
                    failed_tasks.append(task_type)
                    print(f"❌ {task_type.upper()}: 0/{total_tasks} tasks passed (0.0%) - {model_info} - COMPLETED in {end_time - start_time:.1f}s")
            else:
                results[task_type] = {
                    'total': 0,
                    'successful': 0,
                    'failed': 0,
                    'success_rate': 0,
                    'time': end_time - start_time,
                    'model': model_info
                }
                failed_tasks.append(task_type)
                print(f"❌ {task_type.upper()}: No results returned - {model_info} - COMPLETED in {end_time - start_time:.1f}s")
                
        except Exception as e:
            print(f"❌ {task_type.upper()}: Error - {str(e)} - {model_info} - FAILED")
            results[task_type] = {
                'total': 0,
                'successful': 0,
                'failed': 0,
                'success_rate': 0,
                'time': 0,
                'error': str(e),
                'model': model_info
            }
            failed_tasks.append(task_type)
    
    # Print comprehensive summary
    print("\n" + "=" * 80)
    print("🍌 BANANA AGENT COMPREHENSIVE RESULTS SUMMARY")
    print("=" * 80)
    
    print(f"\n🎯 OVERALL STATISTICS:")
    total_tasks = sum(r['total'] for r in results.values())
    total_successful = sum(r['successful'] for r in results.values())
    total_failed = sum(r['failed'] for r in results.values())
    overall_success_rate = (total_successful / total_tasks) * 100 if total_tasks > 0 else 0
    
    print(f"   Total Tasks: {total_tasks}")
    print(f"   Successful: {total_successful}")
    print(f"   Failed: {total_failed}")
    print(f"   Overall Success Rate: {overall_success_rate:.1f}%")
    
    print(f"\n🤖 MODEL USAGE BREAKDOWN:")
    print(f"   Gemini 2.5 Pro Tasks: {len(gemini_tasks)} ({', '.join(gemini_tasks)})")
    print(f"   OpenAI O3 Tasks: {len(openai_tasks)} ({', '.join(openai_tasks)})")
    
    print(f"\n✅ SUCCESSFUL TASK TYPES ({len(successful_tasks)}):")
    for task_type in successful_tasks:
        result = results[task_type]
        print(f"   • {task_type.upper()}: {result['successful']}/{result['total']} ({result['success_rate']:.1f}%) - {result['model']}")
    
    print(f"\n❌ FAILED TASK TYPES ({len(failed_tasks)}):")
    for task_type in failed_tasks:
        result = results[task_type]
        if 'error' in result:
            print(f"   • {task_type.upper()}: ERROR - {result['error']} - {result['model']}")
        else:
            print(f"   • {task_type.upper()}: {result['successful']}/{result['total']} ({result['success_rate']:.1f}%) - {result['model']}")
    
    print(f"\n⏱️ PERFORMANCE SUMMARY:")
    for task_type, result in results.items():
        if result['time'] > 0:
            print(f"   • {task_type.upper()}: {result['time']:.1f}s - {result['model']}")
    
    print("\n🍌 Banana Agent testing completed!")
    return results

if __name__ == "__main__":
    results = test_banana_on_all_task_types()
