import logging
import os
import numpy as np
import binascii
import scapy.all as scapy
from scapy.all import rdpcap

def find_files(data_path, extension=".pcap"):
    pcap_files = []
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith(extension):
                pcap_files.append(os.path.join(root, file))
    return pcap_files

def raw_packet_to_string(packet, remove_ip=True, keep_payload=True):
    ip = packet["IP"]
    if remove_ip:
        PAD_IP_ADDR = "0.0.0.0"
        ip.src, ip.dst = PAD_IP_ADDR, PAD_IP_ADDR
    header = (binascii.hexlify(bytes(ip))).decode()
    if keep_payload:
        try:
            payload = (binascii.hexlify(bytes(packet['Raw']))).decode()
            header = header.replace(payload, '')
        except:
            payload = ''
    else:
        payload = ''
    header = header[:160] if len(header) > 160 else header + '0' * (160 - len(header))
    payload = payload[:480] if len(payload) > 480 else payload + '0' * (480 - len(payload))
    return header, payload

def string_to_hex_array(flow_string):
    return np.array([int(flow_string[i:i + 2], 16) for i in range(0, len(flow_string), 2)])

# def read_5hp_list(pcap_filename, if_augment=False, remove_ip=True, keep_payload=True):
#     packets = scapy.rdpcap(pcap_filename)
#     data = []
#     flow_string_length = 3200
#     # flow_string_length = 64000
#     flow_packet_num = 5
#     # flow_packet_num = 100
#     end = len(packets) if if_augment else flow_packet_num
#     for packet in packets[:end]:
#         try:
#             # ip = packet['IP']
#             header, payload = raw_packet_to_string(packet, remove_ip=remove_ip, keep_payload=keep_payload)
#         except:
#             # continue
#             header, payload = '0' * 160, '0' * 480
#         data.append(header + payload)
#
#     if not if_augment or len(data) <= flow_packet_num:
#         flow_string = ''.join(data)
#         flow_string += '0' * (flow_string_length - len(flow_string))
#         flow_array = string_to_hex_array(flow_string)
#         return [{
#             "data": flow_array,
#         }]
#     else:
#         assert len(data) > flow_packet_num
#         flow_array_list = []
#         for i in range(len(data) - flow_packet_num + 1):
#             flow_string = ''.join(data[i:i + flow_packet_num])
#             flow_array_list.append(string_to_hex_array(flow_string))
#         return [{
#             "data": flow_array,
#         } for flow_array in
#         zip(flow_array_list)]

from scapy.all import rdpcap

def read_5hp_list(pcap_filename, if_augment=False, remove_ip=True, keep_payload=True):
    packets = rdpcap(pcap_filename)
    data = []
    flow_string_length = 3200  # 字符串长度
    flow_packet_num = 5  # 使用的包数

    end = len(packets) if if_augment else flow_packet_num
    meta_info = []  # 用于存储元数据

    for i, packet in enumerate(packets[:end]):
        try:
            # 提取 IP 层信息
            if packet.haslayer('IP'):
                ip = packet['IP']
                src_ip = ip.src
                dst_ip = ip.dst
                proto = ip.proto
            else:
                src_ip = 'N/A'
                dst_ip = 'N/A'
                proto = 'N/A'

            # 提取传输层协议信息（TCP/UDP）
            if packet.haslayer('TCP'):
                sport = packet['TCP'].sport
                dport = packet['TCP'].dport
                protocol = 'TCP'
            elif packet.haslayer('UDP'):
                sport = packet['UDP'].sport
                dport = packet['UDP'].dport
                protocol = 'UDP'
            else:
                sport = 'N/A'
                dport = 'N/A'
                protocol = 'Other'

            # 获取包的原始数据
            header, payload = raw_packet_to_string(packet, remove_ip=remove_ip, keep_payload=keep_payload)

            # 收集元数据信息
            meta_info.append({
                'src_ip': src_ip,
                'dst_ip': dst_ip,
                'src_port': sport,
                'dst_port': dport,
                'protocol': protocol,
                'ip_proto': proto
            })

            # 输出每个包的元数据和包数据
            print(f"Packet {i + 1}:")
            print(f"Source IP: {src_ip}, Destination IP: {dst_ip}, Source Port: {sport}, Destination Port: {dport}, Protocol: {protocol}")
            print(f"Header: {header}")
            print(f"Payload: {payload}")
            print("-" * 50)

        except Exception as e:
            logging.warning(f"Error processing packet: {e}")
            header, payload = '0' * 160, '0' * 480
            meta_info.append({
                'src_ip': 'N/A',
                'dst_ip': 'N/A',
                'src_port': 'N/A',
                'dst_port': 'N/A',
                'protocol': 'N/A',
                'ip_proto': 'N/A'
            })

        data.append(header + payload)

    if not if_augment or len(data) <= flow_packet_num:
        flow_string = ''.join(data)
        flow_string += '0' * (flow_string_length - len(flow_string))
        flow_array = string_to_hex_array(flow_string)

        # 输出生成的 flow_array
        print(f"Generated flow array for the first {flow_packet_num} packets:")
        print(flow_array)
        print("=" * 100)

        return [{
            "data": flow_array,
            "meta": meta_info
        }]
    else:
        assert len(data) > flow_packet_num
        flow_array_list = []
        meta_info_list = []
        for i in range(len(data) - flow_packet_num + 1):
            flow_string = ''.join(data[i:i + flow_packet_num])
            flow_array_list.append(string_to_hex_array(flow_string))
            meta_info_list.append(meta_info[i:i + flow_packet_num])

            # 输出生成的 flow_array 和元数据
            print(f"Generated flow array {i + 1}:")
            print(flow_array_list[-1])
            print(f"Corresponding metadata: {meta_info_list[-1]}")
            print("=" * 100)

        return [{
            "data": flow_array,
            "meta": meta_info_list[i]  # 保存元数据
        } for i, flow_array in enumerate(flow_array_list)]











