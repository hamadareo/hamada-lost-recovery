from setuptools import setup

package_name = "hamada_lost_recovery_ros"
setup(
    name=package_name, version="0.1.0", packages=[package_name],
    data_files=[("share/ament_index/resource_index/packages", ["resource/" + package_name]),
                ("share/" + package_name, ["package.xml"])],
    install_requires=["setuptools"], zip_safe=True,
    entry_points={"console_scripts": ["hamada_lost_recovery_node = hamada_lost_recovery_ros.node:main"]},
)
