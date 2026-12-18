"""Shared model source loading and block tensor layout."""
import ast
from collections import OrderedDict
import math
import types

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F, init


def definitions(path,extra=None,geometry=False,replacements=None):
 text=path.read_text(encoding='utf-8-sig')
 for old,new in (replacements or {}).items():text=text.replace(old,new)
 tree=ast.parse(text,filename=str(path));tree.body=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
 if geometry:
  class Geometry(ast.NodeTransformer):
   def visit_Constant(self,node):
    return ast.copy_location(ast.Constant({33:16,1089:256}[node.value]),node) if type(node.value) is int and node.value in (33,1089) else node
  tree=Geometry().visit(tree)
 namespace=dict(torch=torch,nn=nn,F=F,np=np,init=init,math=math,OrderedDict=OrderedDict,Dataset=torch.utils.data.Dataset)
 namespace.update(extra or {});exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),namespace)
 return types.SimpleNamespace(**namespace)


def rows(y):return y.permute(0,2,3,1).reshape(-1,y.shape[1])


def image(x,y):
 b,_,h,w=y.shape
 return F.fold(x.reshape(b,h*w,256).transpose(1,2),(16*h,16*w),16,stride=16)


def blocks(x):return F.unfold(x,16,stride=16).transpose(1,2).reshape(-1,256)


