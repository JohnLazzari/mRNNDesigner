"""mRNNTorch integration and matrix assembly, independent of the GUI."""

import math
import torch
from copy import copy
from dataclasses import replace
from mrnntorch.mrnn.config_check import mRNNConfig
from mrnntorch.mrnn.mrnn_base import mRNNBase
from mrnntorch.region.input_region import InputRegion
from mrnntorch.region.recurrent_region import RecurrentRegion


def create_region(recurrent, **parameters):
    return (RecurrentRegion if recurrent else InputRegion)(**parameters)


def add_connection(regions, source_name, dst_region_name, dst_region_units, sparsity=None):
    """Use mRNNTorch's public network API to initialize only the new edge.

    The temporary builder shares the existing region objects. It is not finalized,
    allowing the design to grow without reinitializing any existing weights.
    """
    source = regions[source_name]
    destination = regions[dst_region_name]
    if not isinstance(destination, RecurrentRegion):
        raise ValueError('Connections must target recurrent regions.')
    if source.has_connection_to(dst_region_name):
        raise ValueError('This connection already exists.')
    if dst_region_units != destination.num_units:
        raise ValueError('Destination unit count does not match the region.')
    model = mRNNBase(device=source.device)
    model.region_dict = {name: region for name, region in regions.items()
                         if isinstance(region, RecurrentRegion)}
    model.inp_dict = {name: region for name, region in regions.items()
                     if isinstance(region, InputRegion)}
    model.total_num_units = sum(region.num_units for region in model.region_dict.values())
    model.total_num_inputs = sum(region.num_units for region in model.inp_dict.values())
    method = model.add_input_connection if isinstance(source, InputRegion) else model.add_recurrent_connection
    try:
        method(source_name, dst_region_name, sparsity=sparsity)
    except Exception:
        # Initialization may fail after the package has allocated the connection.
        source.connections.pop(dst_region_name, None)
        raise


class NetworkBackend:
    def __init__(self):
        self.regions = {}
        self.region_configurations = {}
        self.connection_configurations = {}

    def load_configuration_json(self, contents):
        """Validate and build a complete replacement before committing it."""
        config = mRNNConfig.model_validate_json(contents, strict=True)
        staged = NetworkBackend()
        for recurrent, entries in ((True, config.recurrent_regions), (False, config.input_regions)):
            for entry in entries:
                parameters = entry.model_dump()
                name = parameters.pop('name')
                if not name.strip() or name in staged.regions:
                    raise ValueError(f'Region names must be nonempty and unique: "{name}".')
                if entry.sign not in ('pos', 'neg'):
                    raise ValueError(f'Region "{name}": sign must be pos or neg.')
                if recurrent and not all(math.isfinite(parameters[key]) for key in ('base_firing', 'init')):
                    raise ValueError(f'Region "{name}": base firing and initial value must be finite.')
                # Match the designer's CPU default when the file omits a device.
                if 'device' not in entry.model_fields_set:
                    parameters['device'] = 'cpu'
                staged.regions[name] = create_region(recurrent, **parameters)
                staged.region_configurations[name] = dict(
                    name=name, type='Recurrent' if recurrent else 'Input', **parameters)
        for recurrent, entries in ((True, config.recurrent_connections), (False, config.input_connections)):
            for entry in entries:
                source, destination = entry.src_region, entry.dst_region
                if source not in staged.regions or destination not in staged.regions:
                    raise ValueError(f'Connection {source} → {destination} references an unknown region.')
                if isinstance(staged.regions[source], RecurrentRegion) != recurrent:
                    raise ValueError(f'Connection {source} → {destination} is in the wrong connection list.')
                units = staged.regions[destination].num_units
                add_connection(staged.regions, source, destination, units, entry.sparsity)
                staged.connection_configurations[source, destination] = dict(
                    src_region_name=source, dst_region_name=destination,
                    dst_region_units=units, sparsity=entry.sparsity)
        for name in ('regions', 'region_configurations', 'connection_configurations'):
            current = getattr(self, name)
            current.clear()
            current.update(getattr(staged, name))

    def configuration_json(self):
        """Serialize construction settings using mRNNTorch's configuration schema."""
        data = dict(recurrent_regions=[], input_regions=[],
                    recurrent_connections=[], input_connections=[])
        for name, region in self.regions.items():
            config = dict(self.region_configurations[name])
            config.pop('type')
            recurrent = isinstance(region, RecurrentRegion)
            if recurrent:
                for field in ('base_firing', 'init'):
                    if isinstance(config.get(field), list):
                        raise ValueError(
                            f'Region "{name}": mRNNTorch JSON requires a single number '
                            f'for {field}. Edit this field before saving.')
            data['recurrent_regions' if recurrent else 'input_regions'].append(config)
            for destination in region.connections:
                connection = self.connection_configurations[(name, destination)]
                data['recurrent_connections' if recurrent else 'input_connections'].append({
                    'src_region': name,
                    'dst_region': destination,
                    'sparsity': connection['sparsity'],
                })
        return mRNNConfig.model_validate(data, strict=True).model_dump_json(indent=2) + '\n'

    def edit_connection(self, source_name, old_destination, configuration):
        """Build a replacement before changing the existing connection."""
        old_key = (source_name, old_destination)
        if configuration == self.connection_configurations[old_key]:
            return
        staged = dict(self.regions)
        staged[source_name] = copy(self.regions[source_name])
        staged[source_name].connections = dict(self.regions[source_name].connections)
        del staged[source_name].connections[old_destination]
        destination = configuration['dst_region_name']
        add_connection(staged, source_name, destination,
                       configuration['dst_region_units'], configuration['sparsity'])
        self.regions[source_name].connections = staged[source_name].connections
        del self.connection_configurations[old_key]
        self.connection_configurations[source_name, destination] = configuration

    def delete_region(self, name):
        del self.regions[name]
        self.region_configurations.pop(name, None)
        for region in self.regions.values():
            region.connections.pop(name, None)
            if getattr(region, 'parent_region', None) == name:
                region.parent_region = None
        for config in self.region_configurations.values():
            if config.get('parent_region') == name:
                config['parent_region'] = None
        for edge in list(self.connection_configurations):
            if name in edge:
                del self.connection_configurations[edge]

    def edit_region(self, old_name, region, configuration):
        """Stage changes before committing; preserve weights unless resized."""
        new_name = configuration['name']
        if new_name != old_name and new_name in self.regions:
            raise ValueError('A region with this name already exists.')
        old = self.regions[old_name]
        staged = {}
        for name, existing in self.regions.items():
            staged[new_name if name == old_name else name] = region if name == old_name else copy(existing)
        for existing in staged.values():
            existing.connections = {}
        configs = {}
        for source_name, source in self.regions.items():
            for destination_name, connection in source.connections.items():
                src = new_name if source_name == old_name else source_name
                dst = new_name if destination_name == old_name else destination_name
                if not isinstance(staged[dst], RecurrentRegion):
                    continue
                config = dict(self.connection_configurations[(source_name, destination_name)])
                config.update(src_region_name=src, dst_region_name=dst,
                              dst_region_units=staged[dst].num_units)
                resized = old.num_units != region.num_units and old_name in (source_name, destination_name)
                if resized:
                    add_connection(staged, **dict(
                        source_name=src, dst_region_name=dst,
                        dst_region_units=staged[dst].num_units, sparsity=config['sparsity']))
                elif source_name == old_name:
                    mask = connection.weight_mask.to(region.device)
                    staged[src].connections[dst] = replace(
                        connection, parameter=connection.parameter.to(region.device),
                        weight_mask=mask,
                        sign_matrix=mask * (1 if region.sign == 'pos' else -1))
                else:
                    staged[src].connections[dst] = connection
                configs[(src, dst)] = config
        region_configs = {}
        for name, config in self.region_configurations.items():
            updated = dict(configuration if name == old_name else config)
            if updated.get('parent_region') == old_name:
                updated['parent_region'] = new_name
            key = new_name if name == old_name else name
            if hasattr(staged[key], 'parent_region'):
                staged[key].parent_region = updated.get('parent_region')
            region_configs[key] = updated
        self.regions.clear()
        self.regions.update(staged)
        self.region_configurations.clear()
        self.region_configurations.update(region_configs)
        self.connection_configurations.clear()
        self.connection_configurations.update(configs)

    def weight_matrix(self):
        """Return signed effective weights and region slices on the CPU.

        Rows are destinations and columns are sources, in insertion order.
        This combined adjacency view includes input regions, whose incoming rows
        remain zero; it is not the recurrent-only matrix used for eigenanalysis.
        """
        blocks = {}
        size = 0
        for name, region in self.regions.items():
            blocks[name] = slice(size, size + region.num_units)
            size += region.num_units
        matrix = torch.zeros((size, size), dtype=torch.float32)
        with torch.no_grad():
            for source_name, source in self.regions.items():
                for destination_name, connection in source.connections.items():
                    effective = (connection.parameter.abs() * connection.weight_mask
                                 * connection.sign_matrix)
                    matrix[blocks[destination_name], blocks[source_name]] = effective.detach().cpu()
        return matrix.numpy(), blocks
