# Data Analysis of E-commerce Customer Event Behaviour 
This programm is writing to show how an e-commerce data can be analyse in order to understand the event behaviour of a customer when shopping online.<br>  


The possible events of a customer online are: 
1. View Item
2. Put Item in the Cart
3. Purchase Item
4. Remove Item from the Cart.  

## SYSTEM ENVIRONMENT SETUP 

I installed python which is 3.9.13. This particular version comes with many pre-installed tools that will help and facilitate the smooth work of this assessment.  I also install the Anaconda software for the development of the machine learning models . Anaconad has a ton of python and machine learning already pre-installed tools and utilities.  I will then need to create a separate python  environment for the assessment to cleanly and efficient work without compromising my system environment. 

## Creating Virtual Environment 
A virtual environment in the anaconda python ecosystem is a separate, isolated, named and a complete working copy of python environment that maintains its own directories, paths and files. The concept of virtual environment makes it a genuine separation of concern. It creates an easy and cleanly distinguished project and avoids the problems of version requirements and dependencies issues. The conda command is basically the most preferred interface for the purpose of managing installation and the virtual environments themselves.  


## Steps to setup the environment 
1) Check if conda is installed by typing:  conda –V
2)	Update conda :  conda update conda
3)	Update any other package if necessary
4)	Create the virtual environment: conda   create   –n   name-of-virtual-env  python=x.x   anaconda 
5)	Press y to proceed
6)	Activate the virtual environment: conda  activate  name-of-virtual-env
7)	Install additional python package: conda  install  -n name-of-virtual-env "package-name"

## Packages installation 
While the virtual environment is still active and open through the conda command terminal I install some other packages. The following were install after the virtual environment creation using conda command:

1) conda install tensorflow
2)	Pip install keras
3)	Pip install pandas
4)	Pip install numpy scipy scikit-learn
5)	Pip install umap-learn
6)	Pip insall category-encoders
7)	Conda install –c conda-forge lightgbm
8)	Pip install shap
9)	Pip install matplotlib
10)	Pip install kmodes

The link below shows a video of how the python program codes works.

[video explaining the code](https://youtu.be/vlmWV8KJM50)