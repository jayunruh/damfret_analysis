#!/usr/bin/env python
# -*- coding: utf-8 -*-

import codecs
import os

from setuptools import setup, find_packages

def read(fname):
    file_path = os.path.join(os.path.dirname(__file__), fname)
    return codecs.open(file_path, encoding="utf-8").read()

setup(
    name='damfret_analysis',
    version='0.0.1',
    author='Jay Unruh',
    description='Notebooks and scripts to analyze DAmFRET cytometry data.',
    url='https://github.com/jayunruh/damfret_analysis',
    license='GNU GPLv2',
    packages=find_packages(),
    python_requires='>=3.6',
    install_requires=["matplotlib","numpy","numba","pandas"],
    py_modules=['damfret_utils','importpw','writepw','imgprofiler']
)
