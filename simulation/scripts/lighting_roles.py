"""用光源类型和自身名称分类，避免父目录Environment把室内灯误归为环境光。"""


def light_role(type_name, path, explicit_role=None):
    if explicit_role:
        if explicit_role not in ['environment','interior']:
            raise ValueError(explicit_role)
        return explicit_role
    if type_name in ['DomeLight','DistantLight']:
        return 'environment'
    name=path.rsplit('/',1)[-1].lower()
    return 'environment' if 'window' in name else 'interior'
