# My First Ai Agent And Workflow: 
Flask web application that integrates with Ollama's Qwen2.5-Coder model to generate test cases and fix errors in Python code. 
The application uses Git to clone repositories, runs coverage analysis using the coverage library, and orchestrates a 
workflow to generate test cases, fix errors, and re-run coverage analysis.

## Functionality and Features
	1. Repository Cloning: The application clones a Git repository using the provided URL.
	2. Coverage Analysis: The application runs coverage analysis on the cloned repository using the coverage library.
	3. Test Case Generation: The application uses Ollama's DeepSeek model to generate test cases for missing lines of code.
	4. Error Fixing: The application uses Ollama's DeepSeek model to fix errors in the generated test cases.
	5. Workflow Orchestration: The application orchestrates a workflow to generate test cases, fix errors, and re-run coverage
       analysis until all missing lines of code are covered.

## Business Value and Potential
	1. The provided code has significant business value and potential in the software development industry. Here are some ways 
	   it can be utilized:
	2. Automated Testing: The application can be used to automate testing for Python projects, reducing the time and effort 
	   required for manual testing.
	3. Code Quality Improvement: By generating test cases and fixing errors, the application can help improve the overall quality
       of the codebase.
	4. Developer Productivity: The application can assist developers in writing test cases and fixing errors, freeing up their 
	   time to focus on more complex tasks.
	5. CI/CD Integration: The application can be integrated with Continuous Integration/Continuous Deployment (CI/CD) pipelines to
       automate testing and code quality checks.
	6. Potential Growth and Expansion

## The provided code has potential for growth and expansion in several areas:
	1. Support for Multiple Programming Languages: The application can be extended to support multiple programming languages, making
       it a more versatile tool for software development teams.
	2. Integration with Other Development Tools: The application can be integrated with other development tools, such as IDEs, version
       control systems, and project management software.
	3. Machine Learning Model Improvements: The application can be improved by fine-tuning the Ollama DeepSeek model or exploring other
       machine learning models that can generate more accurate test cases and fixes.
	4. Cloud-Based Deployment: The application can be deployed as a cloud-based service, making it more accessible to a wider range of 
	   users and providing a scalable solution for large software development teams.

## Chatgpt generated End to End flow for the agent
	1. The AI agent clones the repository
	2. The agent runs test coverage (code lines glowing green/red, representing covered/uncovered sections).
	3. Uncovered lines are highlighted in red, extracted for further processing.
	4. A futuristic LLM system generates new test cases dynamically (represented as an AI brain connecting to code snippets).
	5. The newly suggested test cases are executed (pass/fail indicators).
	6. If passed, commits are pushed (depicted as a commit message with green checkmarks).
	7. If failed, the LLM iterates, refining tests until successful.
	8. Final successful test cases are pushed back to the repository.
	9. Create a Merge Request to the Repo for pushed changes related to newly added test cases

## Logical flow that can be view on Open the Mermaid Live Editor: https://mermaid.live/

    flowchart TD
        A[User Provides Repository URL] --> B[Clone Repository]
        B --> C[Run Test Coverage]
        C --> D{Are there uncovered lines?}
        D -- Yes --> E[Extract Uncovered Lines]
        D -- No --> Z[Workflow Completed]
        E --> F[Generate New Test Cases]
        F --> G[Execute New Test Cases]
        G --> H{Did tests pass?}
        H -- Yes --> I[Commit and Push Test Cases]
        H -- No --> J[Fix Errors and Refine Tests]
        J --> G
        I --> K[Push Final Successful Test Cases]
        K --> L[Create Merge Request]
        L --> M[Merge Request Created]
        M --> N[Workflow Completed]