# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
import IPython
import re
import sphinx
import shutil
sys.path.append(os.path.abspath('../_ext'))
import sphinx.ext.autosummary.generate as g
from sphinx.ext import autodoc as sphinx_autodoc

# -- Project information -----------------------------------------------------

project = 'MindSpore Quantum'
copyright = 'MindSpore'
author = 'MindSpore'

# The full version, including alpha/beta/rc tags
release = '0.13'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
myst_enable_extensions = ["dollarmath", "amsmath"]

lib_path = "/doc-lib/jquery.js"
USE_LIB = os.path.exists(lib_path)
html_context = {'use_lib': USE_LIB}

myst_heading_anchors = 5
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.doctest',
    'sphinx.ext.intersphinx',
    'sphinx.ext.todo',
    'sphinx.ext.coverage',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinxcontrib.jquery',
    'myst_parser',
    'nbsphinx',
    'sphinx.ext.mathjax',
    'IPython.sphinxext.ipython_console_highlighting',
    'custom_anchor',
]

source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

nbsphinx_allow_errors = True

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
local_mathjax_path = '/doc-lib/mathjax/tex-mml-chtml.js'
if os.path.exists(local_mathjax_path):
    mathjax_path = local_mathjax_path
else:
    mathjax_path = 'https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/mathjax/MathJax-4.0.0/tex-mml-chtml.js'

mathjax_options = {
    'async':'async'
}

nbsphinx_requirejs_path = ""

smartquotes_action = 'De'

exclude_patterns = []

suppress_warnings = [
    'nbsphinx',
]

pygments_style = 'sphinx'

autodoc_inherit_docstrings = False

autosummary_generate = True

autosummary_generate_overwrite = False

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'

import sphinx_rtd_theme
layout_target = os.path.join(os.path.dirname(sphinx_rtd_theme.__file__), 'layout.html')
layout_src = '../../../../resource/_static/layout.html'
if os.path.exists(layout_target):
    os.remove(layout_target)
shutil.copy(layout_src, layout_target)

with open(os.path.join(os.path.dirname(sphinx_rtd_theme.__file__), 'breadcrumbs.html'), "r+", encoding="utf8") as f:
    content = f.read()
    content = content.replace(
        '<li><a href="{{ pathto(master_doc) }}" class="icon icon-home" aria-label="Home"></a></li>',
        '<li><a href="{{ pathto(master_doc) }}" class="icon icon-home" aria-label="Home"></a> &raquo;</li>')
    content = content.replace(
        '<li class="breadcrumb-item"><a href="{{ doc.link|e }}">{{ doc.title }}</a></li>',
        '<li class="breadcrumb-item"><a href="{{ doc.link|e }}">{{ doc.title }}</a> &raquo;</li>')
    f.seek(0)
    f.truncate()
    f.write(content)

# Example configuration for intersphinx: refer to the Python standard library.
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', '../../../../resource/python_objects.inv'),
}

# overwriteautosummary_generate add view source for api and more autosummary class availably.
with open('../_ext/overwriteautosummary_generate.txt', 'r', encoding="utf8") as f:
    exec(f.read(), g.__dict__)

# Modify default signatures for autodoc.
autodoc_source_path = os.path.abspath(sphinx_autodoc.__file__)
autodoc_source_re = re.compile(r'stringify_signature\(.*?\)')
get_param_func_str = r"""\
import re
import inspect as inspect_

def remove_typehints_content(text):
    # 初始化括号匹配标记，0为无括号包裹
    bracket_count = 0
    start_idx = -1 # 记录第一个":"的位置

    for i, char in enumerate(text):
        # 1. 找到第一个":"，记录起始位置
        if start_idx == -1 and char == ":":
            start_idx = i
            continue

        # 2. 已找到":"，开始判断括号状态
        if start_idx != -1:
            #当遇到参数值有":"时，跳过删除操作
            if text[start_idx - 1] == '"' or text[start_idx - 1] == "'":
                return text
            # 遇到"("或"["，括号计数+1（进入括号内）
            elif char in ("(", "["):
                bracket_count += 1
            # 遇到")"或"]"，括号计数-1（离开括号内）
            elif char in (")", "]"):
                bracket_count = max(0, bracket_count - 1) # 避免负数值
            # 3. 找到不在括号内的第一个","，执行删除
            elif char == "," and bracket_count == 0:
                return text[:start_idx] + text[i:] # 拼接删除后的内容
            # 4. 找到不在括号内的第一个"="，执行删除
            elif char == "=" and bracket_count == 0:
                return text[:start_idx] + " " +  text[i:] # 拼接删除后的内容，"="前需要有一个空格

    # 若未找到目标","，返回原文本
    return text

def get_param_func(func):
    try:
        source_code = inspect_.getsource(func)
        if func.__doc__:
            source_code = source_code.replace(func.__doc__, '')
        all_params_str = re.findall(r"def [\w_\d\-]+\(([\S\s]*?)(\):|\) ->.*?:)", source_code)
        all_params = re.sub("(self|cls)(,|, )?", '', all_params_str[0][0].replace("\n", "").replace("'", "\""))
        
        if ":" in all_params:
            colon_idx = all_params.find(":")
            # 处理非最后一个":"以后的内容
            while colon_idx != -1 and "," in all_params[colon_idx+1:]:
                all_params = remove_typehints_content(all_params)
                # 最后一个":"以后的内容中包含","
                if colon_idx == all_params.find(":"):
                    break
                colon_idx = all_params.find(":")

        # 去掉最后一个":"以后的内容
        colon_idx = all_params.find(":")
        if colon_idx != -1:
            #当遇到参数值有":"时，跳过后续操作
            if all_params[colon_idx - 1] == '"' or all_params[colon_idx - 1] == "'":
                return all_params
            # 最后一个":"以后的内容中包含"="，需要保留"="及以后的内容
            elif "=" in all_params[colon_idx+1:]:
                all_params = re.sub(":(.*?)=", ' =', all_params)
            # 正常删除最后一个":"以后的内容
            else:
                all_params = re.sub(":.*$", '', all_params)
                # 目前仅有lambda x出现在最后的情况
                if all_params.endswith("lambda x"):
                    all_params += ": ..."
        
        return all_params
    except:
        return ''

def get_obj(obj):
    if isinstance(obj, type):
        return obj.__init__

    return obj
"""

with open(autodoc_source_path, "r+", encoding="utf8") as f:
    code_str = f.read()
    code_str = autodoc_source_re.sub('"(" + get_param_func(get_obj(self.object)) + ")"', code_str, count=0)
    exec(get_param_func_str, sphinx_autodoc.__dict__)
    exec(code_str, sphinx_autodoc.__dict__)

# Repair error content defined in mindspore.
try:
    decorator_list = [("mindquantum/core/operators/fermion_operator.py","Shield api generate bugs",
                       "cxx_base_klass = mqbackend.FermionOperatorBase","# cxx_base_klass = mqbackend.FermionOperatorBase"),
                      ("mindquantum/core/operators/qubit_operator.py","Shield api generate bugs",
                       "cxx_base_klass = mqbackend.QubitOperatorBase","# cxx_base_klass = mqbackend.QubitOperatorBase")]

    base_path = os.path.dirname(os.path.dirname(sphinx.__file__))
    for i in decorator_list:
        with open(os.path.join(base_path, os.path.normpath(i[0])), "r+", encoding="utf8") as f:
            content = f.read()
            if i[2] in content:
                content = content.replace(i[2], i[3])
                f.seek(0)
                f.truncate()
                f.write(content)
except:
    print('mindquantum替换安装包内容失败')

import mindquantum

# Copy source files of en python api from mindquantum repository.
from sphinx.util import logging
logger = logging.getLogger(__name__)

src_dir = os.path.join(os.getenv("MQ_PATH"), 'docs/api_python_en')

for i in os.listdir(src_dir):
    if os.path.isfile(os.path.join(src_dir,i)):
        if os.path.exists('./'+i):
            os.remove('./'+i)
        shutil.copy(os.path.join(src_dir,i),'./'+i)
    else:
        if os.path.exists('./'+i):
            shutil.rmtree('./'+i)
        shutil.copytree(os.path.join(src_dir,i),'./'+i)

# get params for add view source
import json

if os.path.exists('../../../../tools/generate_html/version.json'):
    with open('../../../../tools/generate_html/version.json', 'r+', encoding='utf-8') as f:
        version_inf = json.load(f)
elif os.path.exists('../../../../tools/generate_html/daily.json'):
    with open('../../../../tools/generate_html/daily.json', 'r+', encoding='utf-8') as f:
        version_inf = json.load(f)

if os.getenv("MQ_PATH").split('/')[-1]:
    copy_repo = os.getenv("MQ_PATH").split('/')[-1]
else:
    copy_repo = os.getenv("MQ_PATH").split('/')[-2]

branch = [version_inf[i]['branch'] for i in range(len(version_inf)) if version_inf[i]['name'] == copy_repo][0]
docs_branch = [version_inf[i]['branch'] for i in range(len(version_inf)) if version_inf[i]['name'] == 'tutorials'][0]
cst_module_name = 'mindquantum'
repo_whl = 'mindquantum'
giturl = 'https://atomgit.com/mindspore/'

sys.path.append(os.path.abspath('../../../../resource/sphinx_ext'))
import nbsphinx_mod

sys.path.append(os.path.abspath('../../../../resource/custom_directives'))
from custom_directives import IncludeCodeDirective
from myautosummary import MsPlatformAutoSummary, MsNoteAutoSummary, MsMathAutoSummary

def replace_release_links(app, docname, source):
    if "RELEASE" not in docname.upper():
        return
    content = source[0]
    # mindspore.cn 文档链接: /mindquantum/docs/.../master/
    new_content = re.sub(
        r'(https://www\.mindspore\.cn/mindquantum/docs[^"\s\)]*?)/master/',
        r'\1/r0.13/',
        content
    )
    # atomgit.com 仓库链接
    new_content = re.sub(
        r'(https://atomgit\.com/[^"\s\)]*?)/master/',
        r'\1/r0.13/',
        new_content
    )
    if new_content != content:
        source[0] = new_content

def setup(app):
    app.add_directive('msplatformautosummary', MsPlatformAutoSummary)
    app.add_directive('msnoteautosummary', MsNoteAutoSummary)
    app.add_directive('msmathautosummary', MsMathAutoSummary)
    app.add_directive('includecode', IncludeCodeDirective)
    app.add_config_value('docs_branch', '', True)
    app.add_config_value('branch', '', True)
    app.add_config_value('cst_module_name', '', True)
    app.add_config_value('copy_repo', '', True)
    app.add_config_value('giturl', '', True)
    app.add_config_value('repo_whl', '', True)
    app.connect('source-read', replace_release_links)

src_release = os.path.join(os.getenv("MQ_PATH"), 'RELEASE.md')
des_release = "./RELEASE.md"
with open(src_release, "r", encoding="utf-8") as f:
    data = f.read()
if len(re.findall("\n## (.*?)\n",data)) > 1:
    content = re.findall(r"(## [\s\S\n]*?)\n## ", data)
else:
    content = re.findall(r"(## [\s\S\n]*)", data)
#result = content[0].replace('# MindQuantum', '#', 1)
with open(des_release, "w", encoding="utf-8") as p:
    p.write("# Release Notes\n\n")
    p.write(content[0])