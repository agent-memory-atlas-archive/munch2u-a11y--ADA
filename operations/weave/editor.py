"""Syntax allowed for text transformations performed in the sandbox."""
import ast


BUILTINS=set('list tuple set dict str sorted reversed enumerate zip len min max sum any all map filter bool int'.split())
METHODS=set('lower upper title strip lstrip rstrip capitalize casefold startswith endswith isalpha isdigit isspace split splitlines rsplit partition rpartition removeprefix removesuffix find index count fromkeys keys values items get'.split())
ALLOWED=(ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
         ast.Subscript, ast.Slice, ast.UnaryOp, ast.USub, ast.Not, ast.BoolOp, ast.And, ast.Or,
         ast.Compare, ast.Eq, ast.NotEq, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Lt, ast.Gt,
         ast.LtE, ast.GtE, ast.IfExp, ast.Call, ast.keyword, ast.Attribute,
         ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
         ast.Lambda, ast.arg, ast.arguments)


def expression(text):
    node=ast.parse(text.strip(),mode='eval').body
    nodes=list(ast.walk(node))
    locals_={x.id for x in nodes if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store)}
    locals_.update(x.arg for x in nodes if isinstance(x,ast.arg))
    if locals_ & (BUILTINS|{'lines'}) or any(not n.isascii() or n.startswith('_') for n in locals_):
        raise ValueError('invalid binding')
    for x in nodes:
        if not isinstance(x,ALLOWED):
            raise ValueError('unsupported syntax '+type(x).__name__)
        if isinstance(x,ast.Name) and x.id not in BUILTINS|locals_|{'lines'}:
            raise ValueError('unavailable name '+x.id)
        if isinstance(x,ast.Attribute) and x.attr not in METHODS:
            raise ValueError('unavailable method '+x.attr)
        if isinstance(x,ast.Call) and not (isinstance(x.func,ast.Attribute) or
                                           isinstance(x.func,ast.Name) and x.func.id in BUILTINS):
            raise ValueError('indirect call')
        if isinstance(x,ast.keyword) and x.arg not in ('key','reverse','default'):
            raise ValueError('unsupported keyword')
        if isinstance(x,ast.comprehension) and x.is_async:
            raise ValueError('async')
        if isinstance(x,ast.Constant) and type(x.value) not in (str,int,bool,type(None)):
            raise ValueError('constant type')
    return ast.unparse(node),len([x for x in nodes if not isinstance(x,(ast.Load,ast.Store))])
