from roboflow import Roboflow
import os

def download_dataset(api_key, workspace, project, version, location="."):
    """
    Downloads a dataset from Roboflow Universe.

    Args:
        api_key (str): Roboflow API Key.
        workspace (str): Workspace ID.
        project (str): Project ID.
        version (int): Dataset version.
        location (str): Directory to download the dataset into. Defaults to current directory.

    Returns:
        str: Path to the downloaded dataset, or None if failed.
    """
    try:
        rf = Roboflow(api_key=api_key)
        project_obj = rf.workspace(workspace).project(project)
        dataset = project_obj.version(version).download("yolov8", location=location)
        return dataset.location
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None
