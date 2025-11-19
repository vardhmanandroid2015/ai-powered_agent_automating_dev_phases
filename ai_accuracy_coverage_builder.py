import ollama
from flask import Flask, render_template, request, jsonify
from git import Repo, GitCommandError
from dotenv import load_dotenv
import os
import gitlab
import subprocess
import coverage
from pathlib import Path
import ast
import logging
import re
from ollama._types import ResponseError
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError

# Load environment variables
load_dotenv()


# Configuration class
class Config:
    MODEL_NAME = os.environ.get('MODEL_NAME', 'qwen2.5-coder:1.5b')
    CLONE_DIR = "cloned_repo"
    TESTS_DIR = Path(Path.cwd(), CLONE_DIR, "tests")
    GITLAB_TOKEN = os.environ.get("GITLAB_TOKEN", "")
    GITLAB_URL = os.environ.get("GITLAB_URL", "https://gitlab.com")
    MAX_TEST_ATTEMPTS = 5
    PACKAGES_TO_COVER = ["airthmatic_maths_system"]


# Logger setup
class LoggerSetup:
    @staticmethod
    def get_logger():
        # Configure logging
        logging.basicConfig(level=logging.DEBUG,
                            format='%(asctime)s %(levelname)s: %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')
        return logging.getLogger(__name__)


logger = LoggerSetup.get_logger()


# Task Manager Class
class TaskManager:
    current_task = None

    @staticmethod
    def run_task_with_timeout(task_func, timeout, *args, **kwargs):
        """
        Run a task with a timeout. If the task exceeds the timeout, it will be cancelled.
        """

        def task_wrapper():
            try:
                TaskManager.current_task = task_func(*args, **kwargs)
            except Exception as e:
                TaskManager.current_task = {"status": "error", "message": str(e)}

        # Run the task in a separate thread
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(task_wrapper)
            try:
                future.result(timeout=timeout)  # Wait for the task to complete or timeout
            except TimeoutError:
                return {"status": "error", "message": "Task timed out and was cancelled."}
            finally:
                TaskManager.current_task = None  # Reset the task after completion or timeout

        return TaskManager.current_task


# Repository Manager Class
class RepositoryManager:
    @staticmethod
    def clone_repo(repo_url):
        """Clone a repository or return a message if it's already cloned."""
        if os.path.exists(Config.CLONE_DIR):
            logger.info("Repository already cloned.")
        else:
            Repo.clone_from(repo_url, Config.CLONE_DIR)
            logger.info("Repository cloned successfully.")

    @staticmethod
    def push_tests_to_branch(repo_url, branch_name="ai-generated-tests"):
        """
        Push the generated test files to a new branch in the Git repository.
        """
        try:
            # Check if repo is already cloned
            if not os.path.exists(Config.CLONE_DIR):
                logger.error("Repository not cloned yet. Please clone it first.")
                return {
                    "status": "error",
                    "message": "Repository not cloned yet. Please clone it first."
                }

            # Initialize Git repo object
            repo = Repo(Config.CLONE_DIR)

            # Check if remote is configured correctly
            if not repo.remotes:
                logger.error("No remote configured for the repository.")
                return {
                    "status": "error",
                    "message": "No remote configured for the repository."
                }

            origin = repo.remotes.origin

            # Fetch latest changes
            origin.fetch()

            # Check if branch already exists locally and delete it if it does
            if branch_name in repo.heads:
                # Stash any uncommitted changes before switching branches
                if repo.is_dirty():
                    logger.info("Stashing uncommitted changes before switching branches.")
                    repo.git.stash()

                # Switch to the default branch (main/master) before deleting the branch
                default_branch = "main" if "main" in repo.heads else "master"
                repo.git.checkout(default_branch)

                # Delete the branch
                repo.delete_head(branch_name, force=True)

            # Create a new branch from current HEAD
            new_branch = repo.create_head(branch_name)
            new_branch.checkout()

            # Check for untracked test files
            untracked_files = []
            test_files_count = 0

            for root, _, files in os.walk(Config.TESTS_DIR):
                for file in files:
                    if file.startswith("test_generated_") and file.endswith(".py"):
                        file_path = os.path.join(root, file)
                        rel_path = os.path.relpath(file_path, Config.CLONE_DIR)

                        # Check if the file is untracked
                        if rel_path in repo.untracked_files:
                            untracked_files.append(rel_path)

                        # Add the file to git
                        repo.git.add(file_path)
                        test_files_count += 1

            # Only commit if there are files to commit
            if test_files_count > 0:
                # Commit changes
                repo.git.commit("-m", f"Add {test_files_count} AI-generated test files")

                # Check if the branch exists on the remote
                if branch_name in [ref.name for ref in origin.refs]:
                    logger.info(f"Branch {branch_name} exists on remote. Resetting local branch to match remote.")
                    try:
                        # Reset the local branch to match the remote branch
                        repo.git.reset("--hard", f"origin/{branch_name}")
                    except GitCommandError as e:
                        logger.error(f"Failed to reset local branch to match remote: {e}")
                        return {
                            "status": "error",
                            "message": f"Failed to reset local branch to match remote: {str(e)}"
                        }

                # Push the branch to remote
                try:
                    repo.git.push("--set-upstream", "origin", branch_name, "--force")
                    logger.info(f"Successfully pushed {test_files_count} test files to branch {branch_name}")
                    return {
                        "status": "success",
                        "message": f"Successfully pushed {test_files_count} test files to branch {branch_name}",
                        "branch_name": branch_name,
                        "files_pushed": test_files_count
                    }
                except GitCommandError as e:
                    logger.error(f"Failed to push branch to remote: {e}")
                    return {
                        "status": "error",
                        "message": f"Failed to push branch to remote: {str(e)}"
                    }
            else:
                logger.warning("No test files found to commit.")
                return {
                    "status": "warning",
                    "message": "No test files found to commit."
                }

        except Exception as e:
            logger.error(f"Error pushing tests to branch: {e}", exc_info=True)
            return {
                "status": "error",
                "message": f"Error pushing tests to branch: {str(e)}"
            }


# Code Analysis Class
class CodeAnalyzer:
    @staticmethod
    def extract_missing_code(file_path, missing_lines):
        """
        Extract the actual code for the missing lines from a file.
        """
        with open(file_path, "r") as file:
            lines = file.readlines()
        missing_code = []
        for line_number in missing_lines:
            # Convert line_number to integer
            try:
                line_number = int(line_number)
            except ValueError:
                continue  # Skip invalid line numbers
            if 1 <= line_number <= len(lines):
                missing_code.append(f"Line {line_number}: {lines[line_number - 1].strip()}")
        return "\n".join(missing_code)

    @staticmethod
    def is_valid_python_code(code):
        """
        Check if the provided code is valid Python syntax.
        """
        try:
            ast.parse(code)
            return True
        except SyntaxError as e:
            logger.error(f"Invalid Python code: {e}")
            return False

    @staticmethod
    def extract_python_code(response):
        """
        Extract Python code from the LLM's response.
        """
        # Look for code blocks enclosed in triple backticks
        code_blocks = re.findall(r"```python(.*?)```", response, re.DOTALL)
        if code_blocks:
            return code_blocks[0].strip()

        # Look for indented code blocks
        code_blocks = re.findall(r"^( {4}.*\n)+", response, re.MULTILINE)
        if code_blocks:
            return "\n".join([line.strip() for line in code_blocks[0].splitlines()]).strip()

        # If no code blocks are found, return the entire response (assuming it's Python code)
        return response.strip()

    @staticmethod
    def extract_project_details(repo_url):
        """
        Extract project namespace and name from GitLab URL.
        """
        try:
            # Handle URLs like https://gitlab.com/namespace/project.git or git@gitlab.com:namespace/project.git
            if repo_url.startswith("https://"):
                # Remove protocol and domain
                path = repo_url.split("https://")[1].split("/", 1)[1]
                # Remove .git if present
                if path.endswith(".git"):
                    path = path[:-4]
            elif repo_url.startswith("git@"):
                # Extract path after :
                path = repo_url.split(":", 1)[1]
                # Remove .git if present
                if path.endswith(".git"):
                    path = path[:-4]
            else:
                logger.error(f"Unsupported repository URL format: {repo_url}")
                return None

            # Ensure the path is in the correct format (namespace/project)
            return path
        except Exception as e:
            logger.error(f"Error extracting project details: {e}")
            return None


# Coverage Manager Class
class CoverageManager:
    @staticmethod
    def run_coverage():
        """
        Run pytest with coverage for specific packages under cloned_repo.
        """
        # Construct the --cov argument
        cov_args = [f"--cov={package}" for package in Config.PACKAGES_TO_COVER]

        # Run pytest with coverage for the specified packages and tests in the TESTS_DIR
        try:
            subprocess.run(["pytest", "--cov", Config.CLONE_DIR] + cov_args, check=True)
        except subprocess.CalledProcessError as e:
            logger.error(f"Error running pytest: {e}")
            return {}

        # Parse coverage report
        cov = coverage.Coverage()
        cov.load()
        missing_code = {}
        for root, _, files in os.walk(Config.CLONE_DIR):  # Iterate over all files in the cloned repository
            for file in files:
                if file.endswith(".py"):
                    file_path = os.path.join(root, file)
                    try:
                        analysis = cov.analysis(file_path)
                        print(analysis)
                        if analysis[3]:  # Check if there are any missing lines
                            missing_lines = list(analysis[3])  # Convert the set to a list
                            if missing_lines:
                                missing_code[file_path] = CodeAnalyzer.extract_missing_code(file_path, missing_lines)
                                print(missing_code[file_path])
                    except coverage.CoverageException as e:
                        logger.error(f"Error parsing coverage report for {file_path}: {e}")

        return missing_code

    @staticmethod
    def calculate_coverage_metrics(missing_code):
        total_files = 0
        files_with_missing = 0
        total_missing_lines = 0

        for root, _, files in os.walk(Config.CLONE_DIR):
            for file in files:
                if file.endswith(".py"):
                    total_files += 1
                    file_path = os.path.join(root, file)
                    if file_path in missing_code and missing_code[file_path]:
                        files_with_missing += 1
                        total_missing_lines += len(missing_code[file_path].split("\n"))

        percent_files_with_full_coverage = round((total_files - files_with_missing) / max(1, total_files) * 100, 2)

        return {
            "total_files": total_files,
            "files_with_missing": files_with_missing,
            "files_with_full_coverage": total_files - files_with_missing,
            "percent_files_with_full_coverage": percent_files_with_full_coverage,
            "total_missing_lines": total_missing_lines
        }

    @staticmethod
    def calculate_file_coverage(file_path, missing_code):
        if file_path in missing_code and missing_code[file_path]:
            missing_lines = len(missing_code[file_path].split("\n"))
            return {
                "has_missing": True,
                "missing_lines": missing_lines
            }
        else:
            return {
                "has_missing": False,
                "missing_lines": 0
            }


# AI Model Manager Class
class AIModelManager:
    @staticmethod
    def generate_test_case(file_path, missing_code):
        """
        Generate a pytest test case for the provided missing lines of code.
        """
        # Determine the package name from the file path
        relative_path = os.path.relpath(file_path, Config.CLONE_DIR)
        package_path = os.path.dirname(relative_path).replace(os.sep, ".")
        module_name = os.path.basename(file_path).split('.')[0]

        # Create a proper import path
        if package_path:
            import_path = f"{package_path}.{module_name}"
        else:
            import_path = module_name

        prompt = f"""
        Generate a pytest test case for the following lines of code:
        {missing_code}

        The code is part of the {import_path} module.

        Provide **only Python code** for the test case. Do not include explanations or additional text.
        The test case should be complete and executable.
        """
        logger.debug(f"Sending prompt to LLM:\n{prompt}")
        try:
            response = ollama.chat(
                model=Config.MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that generates Python test cases."},
                    {"role": "user", "content": prompt},
                ],
                options={"max_tokens": 500},
            )
            generated_code = response["message"]["content"].strip()
            logger.debug(f"Received response from LLM:\n{generated_code}")

            # Extract only Python code from the response
            python_code = CodeAnalyzer.extract_python_code(generated_code)
            logger.debug(f"Extracted Python code:\n{python_code}")

            # Add the necessary import statement
            import_statement = f"from {import_path} import *\n\n"
            python_code = import_statement + python_code
            return python_code

        except ResponseError as e:
            logger.error(f"OLLAMA memory error: {e}")
            return None  # Return None to indicate failure
        except Exception as e:
            logger.error(f"Unexpected error generating test case: {e}")
            return None  # Return None to indicate failure

    @staticmethod
    def fix_errors(error_log):
        """
        Fix errors in the generated test case.
        """
        prompt = f"""
        Fix the following test error:
        {error_log}

        Provide **only Python code** for the fixed test. Do not include explanations or additional text.
        The test should be complete and executable.
        Return the ENTIRE fixed test file, not just the part that needed to be changed.
        """
        logger.debug(f"Sending prompt to LLM:\n{prompt}")
        try:
            response = ollama.chat(
                model=Config.MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that fixes Python test errors."},
                    {"role": "user", "content": prompt},
                ],
                options={"max_tokens": 1000},  # Increased to get the full test file
            )
            generated_fix = response["message"]["content"].strip()
            logger.debug(f"Received response from LLM:\n{generated_fix}")

            # Extract only Python code from the response
            python_code = CodeAnalyzer.extract_python_code(generated_fix)
            logger.debug(f"Extracted Python code:\n{python_code}")
            return python_code
        except ResponseError as e:
            logger.error(f"OLLAMA memory error: {e}")
            return None  # Return None to indicate failure
        except Exception as e:
            logger.error(f"Unexpected error fixing test: {e}")
            return None  # Return None to indicate failure


# GitLab Integration Class
class GitLabIntegration:
    @staticmethod
    def get_gitlab_client():
        """
        Initialize GitLab client with the provided token.
        """
        try:
            if not Config.GITLAB_TOKEN:
                logger.error("GitLab token not provided. Please set GITLAB_TOKEN environment variable.")
                return None

            gl = gitlab.Gitlab(Config.GITLAB_URL, private_token=Config.GITLAB_TOKEN)
            gl.auth()
            return gl
        except gitlab.exceptions.GitlabAuthenticationError as e:
            logger.error(f"GitLab authentication error: {e}")
            return None
        except Exception as e:
            logger.error(f"Error initializing GitLab client: {e}")
            return None

    @staticmethod
    def create_merge_request(repo_url, source_branch, target_branch="main", title=None, description=None):
        """
        Create a merge request using the GitLab API.
        """
        try:
            # Push the branch to the remote repository
            push_result = RepositoryManager.push_tests_to_branch(repo_url, source_branch)
            if push_result.get("status") != "success":
                return push_result

            # Initialize GitLab client
            gl = gitlab.Gitlab(Config.GITLAB_URL, private_token=Config.GITLAB_TOKEN)
            gl.auth()

            # Extract project path from the repository URL
            repo_path = CodeAnalyzer.extract_project_details(repo_url)
            if not repo_path:
                return {
                    "status": "error",
                    "message": "Failed to extract project details from repository URL."
                }

            # Get the project
            project = gl.projects.get(repo_path)

            # Create the merge request
            mr = project.mergerequests.create({
                'source_branch': source_branch,
                'target_branch': target_branch,
                'title': title or f"Add AI-generated tests from {source_branch}",
                'description': description or "This merge request adds AI-generated tests to improve coverage.",
                'remove_source_branch': True  # Optional: Delete the source branch after merge
            })

            return {
                "status": "success",
                "message": f"Merge request created successfully: {mr.web_url}",
                "mr_id": mr.iid,
                "mr_url": mr.web_url,
                "branch_name": source_branch,
                "title": title,
                "description": description
            }

        except gitlab.exceptions.GitlabAuthenticationError as e:
            logger.error(f"GitLab authentication error: {e}")
            return {
                "status": "error",
                "message": "Failed to authenticate with GitLab. Please check your token."
            }
        except gitlab.exceptions.GitlabGetError as e:
            logger.error(f"Failed to get project {repo_path}: {e}")
            return {
                "status": "error",
                "message": f"Failed to get project {repo_path}: {str(e)}"
            }
        except gitlab.exceptions.GitlabCreateError as e:
            logger.error(f"Failed to create merge request: {e}")
            return {
                "status": "error",
                "message": f"Failed to create merge request: {str(e)}"
            }
        except Exception as e:
            logger.error(f"Error creating merge request: {e}", exc_info=True)
            return {
                "status": "error",
                "message": f"Error creating merge request: {str(e)}"
            }

    @staticmethod
    def review_merge_request(repo_url, mr_id):
        """
        Provide a link to the merge request for manual review.
        """
        try:
            # Extract the repository path from the URL
            if repo_url.startswith("https://"):
                repo_path = repo_url.split("https://")[1].replace(".git", "")
            elif repo_url.startswith("git@"):
                repo_path = repo_url.split("git@")[1].replace(":", "/").replace(".git", "")
            else:
                return {
                    "status": "error",
                    "message": "Unsupported repository URL format."
                }

            # Construct the merge request URL (GitLab/GitHub specific)
            if "gitlab.com" in repo_path:
                mr_url = f"https://{repo_path}/-/merge_requests/{mr_id}"
            elif "github.com" in repo_path:
                mr_url = f"https://{repo_path}/pull/{mr_id}"
            else:
                return {
                    "status": "warning",
                    "message": "Merge request URL cannot be generated automatically. Please review it manually.",
                    "mr_id": mr_id
                }

            return {
                "status": "success",
                "message": f"Please review the merge request manually.",
                "mr_id": mr_id,
                "mr_url": mr_url
            }

        except Exception as e:
            logger.error(f"Error reviewing merge request: {e}", exc_info=True)
            return {
                "status": "error",
                "message": f"Error reviewing merge request: {str(e)}"
            }


# Workflow Orchestrator Class
class WorkflowOrchestrator:
    @staticmethod
    def workflow():
        # Get initial coverage metrics
        initial_missing_code = CoverageManager.run_coverage()
        if not any(initial_missing_code.values()):
            logger.info("No missing lines of code found. Workflow completed.")
            initial_coverage = CoverageManager.calculate_coverage_metrics(initial_missing_code)
            response = {
                "status": "success",
                "message": "No missing code to cover.",
                "initial_coverage": initial_coverage,
                "final_coverage": initial_coverage,
                "improvement": {
                    "files_improved": 0,
                    "lines_covered": 0,
                    "percent_improvement": 0.0
                },
                "results": []
            }
            logger.debug(f"Returning response: {response}")
            return response

        # Calculate initial coverage metrics
        initial_coverage = CoverageManager.calculate_coverage_metrics(initial_missing_code)
        logger.info(f"Initial coverage metrics: {initial_coverage}")

        results = []

        # Track iterations for each file
        file_iterations = {}

        for file_path, code in initial_missing_code.items():
            if not code:
                continue

            logger.debug(f"Missing lines of code for {file_path}:\n{code}")

            # Initialize file iterations tracking
            file_iterations[file_path] = {
                "attempts": [],
                "initial_missing": len(code.split("\n"))
            }

            test_case = AIModelManager.generate_test_case(file_path, code)

            if test_case is None:  # Check if test case generation failed
                logger.error(f"Failed to generate test case for {file_path} due to OLLAMA memory error.")
                results.append({
                    "file": file_path,
                    "status": "error",
                    "message": "Failed to generate test case due to insufficient memory.",
                    "iterations": []
                })
                continue

            if not CodeAnalyzer.is_valid_python_code(test_case):
                logger.error(f"Invalid Python code generated for {file_path}. Skipping.")
                results.append({
                    "file": file_path,
                    "status": "error",
                    "message": "Invalid Python code generated",
                    "iterations": []
                })
                continue

            # Create test file name based on the original file
            module_name = os.path.basename(file_path).split('.')[0]
            test_file = os.path.join(Config.TESTS_DIR, f"test_generated_{module_name}.py")

            with open(test_file, "w") as f:
                f.write(test_case)

            # Loop to fix test errors until the test passes or max attempts reached
            max_attempts = Config.MAX_TEST_ATTEMPTS
            attempt = 0
            iterations = []

            while attempt < max_attempts:
                attempt += 1
                logger.info(f"Running test attempt {attempt}/{max_attempts} for {file_path}")

                # Run the test
                result = subprocess.run(["pytest", test_file], capture_output=True, text=True)

                # Get current coverage after this attempt
                current_missing_code = CoverageManager.run_coverage()
                current_file_coverage = CoverageManager.calculate_file_coverage(file_path, current_missing_code)

                # Track iteration details
                iteration = {
                    "attempt": attempt,
                    "passed": result.returncode == 0,
                    "coverage": current_file_coverage,
                    "error": result.stderr if result.returncode != 0 else None
                }
                iterations.append(iteration)
                file_iterations[file_path]["attempts"].append(iteration)

                if result.returncode == 0:
                    logger.info(f"Test passed on attempt {attempt}.")
                    results.append({
                        "file": file_path,
                        "status": "success",
                        "message": f"Test passed on attempt {attempt}",
                        "initial_missing": file_iterations[file_path]["initial_missing"],
                        "final_missing": current_file_coverage["missing_lines"],
                        "iterations": iterations
                    })
                    break

                # Test failed, try to fix it
                logger.error(f"Test failed with error:\n{result.stderr}")

                # Get combined error output
                error_output = result.stderr if result.stderr else result.stdout

                # Generate a fix for the test
                fix = AIModelManager.fix_errors(error_output)

                if fix is None:  # Check if fix generation failed
                    logger.error(f"Failed to fix test for {file_path} due to OLLAMA memory error.")
                    results.append({
                        "file": file_path,
                        "status": "error",
                        "message": "Failed to fix test due to insufficient memory.",
                        "iterations": iterations
                    })
                    break

                if not CodeAnalyzer.is_valid_python_code(fix):
                    logger.error(f"Invalid Python code generated for fixing errors. Skipping.")
                    results.append({
                        "file": file_path,
                        "status": "error",
                        "message": "Invalid fix code generated",
                        "iterations": iterations
                    })
                    break

                # Write the fixed test to the test file (not the original source file)
                with open(test_file, "w") as f:
                    f.write(fix)

                logger.info(f"Applied fix attempt {attempt}. Retrying test.")

            # If we exhausted all attempts, report failure
            if attempt >= max_attempts and result.returncode != 0:
                logger.error(f"Failed to fix test after {max_attempts} attempts.")
                results.append({
                    "file": file_path,
                    "status": "error",
                    "message": f"Failed to fix after {max_attempts} attempts",
                    "initial_missing": file_iterations[file_path]["initial_missing"],
                    "final_missing": current_file_coverage["missing_lines"],
                    "iterations": iterations
                })

        # Get final coverage metrics
        final_missing_code = CoverageManager.run_coverage()
        final_coverage = CoverageManager.calculate_coverage_metrics(final_missing_code)
        logger.info(f"Final coverage metrics: {final_coverage}")

        # Calculate improvement
        improvement = {
            "files_improved": sum(1 for r in results if r.get("status") == "success"),
            "lines_covered": initial_coverage["total_missing_lines"] - final_coverage["total_missing_lines"],
            "percent_improvement": round(
                (initial_coverage["total_missing_lines"] - final_coverage["total_missing_lines"]) / max(1,
                                                                                                        initial_coverage[
                                                                                                            "total_missing_lines"]) * 100,
                2)
        }

        return {
            "status": "success",
            "message": f"Workflow completed. {improvement['files_improved']} files improved with {improvement['lines_covered']} lines newly covered ({improvement['percent_improvement']}% improvement).",
            "initial_coverage": initial_coverage,
            "final_coverage": final_coverage,
            "improvement": improvement,
            "results": results
        }


# Flask App Setup
app = Flask(__name__)


# Flask Routes
@app.route("/")
def index():
    return render_template("index_after_dark_theme_changes.html")


@app.route("/clone", methods=["POST"])
def clone_route():
    repo_url = request.form["repo_url"]
    try:
        RepositoryManager.clone_repo(repo_url)
        return jsonify({"status": "success", "message": "Repository cloned successfully."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


@app.route("/coverage", methods=["POST"])
def coverage_route():
    try:
        missing_code = CoverageManager.run_coverage()
        return jsonify({"missing_code": missing_code})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


@app.route("/workflow", methods=["POST"])
def workflow_route():
    try:
        results = WorkflowOrchestrator.workflow()
        return jsonify(results)
    except Exception as e:
        logger.error(f"Error in workflow: {e}", exc_info=True)
        return jsonify({
            "status": "error",
            "message": f"Error running workflow: {str(e)}",
            "error_details": traceback.format_exc()
        }), 500


# New routes for GitLab integration
@app.route("/push_tests", methods=["POST"])
def push_tests_route():
    repo_url = request.form.get("repo_url", "")
    branch_name = request.form.get("branch_name", "ai-generated-tests")

    if not repo_url:
        return jsonify({
            "status": "error",
            "message": "Repository URL is required"
        }), 400

    try:
        result = RepositoryManager.push_tests_to_branch(repo_url, branch_name)
        return jsonify(result)
    except Exception as e:
        logger.error(f"Error pushing tests: {e}", exc_info=True)
        return jsonify({
            "status": "error",
            "message": f"Error pushing tests: {str(e)}",
            "error_details": traceback.format_exc()
        }), 500


@app.route("/create_mr", methods=["POST"])
def create_mr_route():
    repo_url = request.form.get("repo_url", "")
    source_branch = request.form.get("source_branch", "ai-generated-tests")
    target_branch = request.form.get("target_branch", "main")
    title = request.form.get("title", "")
    description = request.form.get("description", "")

    if not repo_url:
        return jsonify({
            "status": "error",
            "message": "Repository URL is required"
        }), 400

    try:
        result = GitLabIntegration.create_merge_request(repo_url, source_branch, target_branch, title, description)
        return jsonify(result)
    except Exception as e:
        logger.error(f"Error creating merge request: {e}", exc_info=True)
        return jsonify({
            "status": "error",
            "message": f"Error creating merge request: {str(e)}",
            "error_details": traceback.format_exc()
        }), 500


@app.route("/review_mr", methods=["POST"])
def review_mr_route():
    repo_url = request.form.get("repo_url", "")
    mr_id = request.form.get("mr_id", "")

    if not repo_url or not mr_id:
        return jsonify({
            "status": "error",
            "message": "Repository URL and MR ID are required"
        }), 400

    try:
        result = GitLabIntegration.review_merge_request(repo_url, mr_id)
        return jsonify(result)
    except Exception as e:
        logger.error(f"Error reviewing merge request: {e}", exc_info=True)
        return jsonify({
            "status": "error",
            "message": f"Error reviewing merge request: {str(e)}",
            "error_details": traceback.format_exc()
        }), 500


@app.route("/run_task", methods=["POST"])
def run_task_route():
    task_type = request.form.get("task_type", "")
    timeout = int(request.form.get("timeout", 300))  # Default 5 minutes

    if not task_type:
        return jsonify({
            "status": "error",
            "message": "Task type is required"
        }), 400

    try:
        if task_type == "workflow":
            result = TaskManager.run_task_with_timeout(WorkflowOrchestrator.workflow, timeout)
        else:
            return jsonify({
                "status": "error",
                "message": f"Unknown task type: {task_type}"
            }), 400

        return jsonify(result)
    except Exception as e:
        logger.error(f"Error running task: {e}", exc_info=True)
        return jsonify({
            "status": "error",
            "message": f"Error running task: {str(e)}",
            "error_details": traceback.format_exc()
        }), 500


if __name__ == "__main__":
    # Create an environment variable to determine if we're in debug mode
    debug_mode = os.environ.get("FLASK_DEBUG", "True").lower() == "true"

    # Disable auto-reload when running the workflow to prevent interruptions
    app.run(debug=debug_mode, use_reloader=False)
