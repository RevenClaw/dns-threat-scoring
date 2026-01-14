"""Cross-platform script to run the Streamlit app."""

import subprocess
import sys
import os

def main():
    """Run the Streamlit app."""
    app_path = os.path.join('app', 'streamlit_app.py')
    
    if not os.path.exists(app_path):
        print(f"Error: {app_path} not found.")
        sys.exit(1)
    
    print("Starting DNS Threat Scorer App...")
    try:
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', app_path])
    except KeyboardInterrupt:
        print("\nApp stopped by user.")
    except Exception as e:
        print(f"Error running app: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()

