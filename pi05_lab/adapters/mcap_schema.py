"""Shared, offline decoder for embedded Galbot MCAP schemas."""
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from backend.core import need

VIEWS={'head_left':'/cam_head_f/stereo_color_l/video','left_hand':'/cam_arm_l/color/video','right_hand':'/cam_arm_r/color/video'}
TOPICS=list(VIEWS.values())+['singorix/wbcs/sensor','singorix/wbcs/target','singorix_omnilink/scaled_device_robot_data']
FPS=30

def model(schema):
    pool=descriptor_pool.DescriptorPool()
    files=list(descriptor_pb2.FileDescriptorSet.FromString(schema.data).file)
    while files:
        before=len(files)
        for f in files.copy():
            try: pool.Add(f)
            except TypeError: continue
            files.remove(f)
        need(len(files)<before,'schema dependencies')
    return message_factory.GetMessageClass(pool.FindMessageTypeByName(schema.name))
