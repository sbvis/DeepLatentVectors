"""
Ref: Avoiding Latent Variable Collapse with Generative Skip Models (https://proceedings.mlr.press/v89/dieng19a.html)
 - https://github.com/yoonkim/skip-vae (tried, but did not work)
"""

import pdb
import traceback

import torch
import monai
import torchsummary
import torch.nn as nn
import monai.networks.blocks.convolutions

class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x

class MyAutoEncoder(torch.nn.Module):

    def __init__(self, inChannel, outChannel, channels, useSkipConnections, returnLatent, variationalLatent=False, verbose=False, useZSkip=False):
        # super(UNetAutoEncoder, self).__init__()
        super().__init__()

        self.channels           = channels
        self.inChannel          = inChannel
        self.outChannel         = outChannel
        self.useSkipConnections = useSkipConnections
        self.returnLatent       = returnLatent
        self.variationalLatent  = variationalLatent
        self.verbose            = verbose
        self.useZSkip           = useZSkip
        print ('\n [UNetAutoEncoder] - useSkipConnections: ', useSkipConnections, ' || returnLatent: ', returnLatent, ' || variationalLatent: ', variationalLatent)

        # Step 1 - Build encoder
        self.encoderBlockList          = torch.nn.ModuleList()
        self.encoderBlockDownSampleList = torch.nn.ModuleList()
        for channelID, channelCount in enumerate(channels):

            # Step 1.0 - Init
            if channelID == 0: inChannelThis = inChannel
            else             : inChannelThis = channels[channelID-1]
            
            # Step 1.1 - Convolution
            convUnit = monai.networks.blocks.convolutions.ResidualUnit(spatial_dims=3, in_channels=inChannelThis, out_channels=channelCount, dropout=0.1)
            self.encoderBlockList.append(convUnit)
            
            # Step 1.2 - Downsampling
            if channelID < len(channels)-1:
                poolUnit = monai.networks.blocks.convolutions.Convolution(spatial_dims=3, in_channels=channelCount, out_channels=channelCount, strides=2)
            else:
                poolUnit = Identity()
                
            self.encoderBlockDownSampleList.append(poolUnit)
        
        # Step 2 - Build variational latent space
        if self.variationalLatent:
            self.latentMeanUnit   = monai.networks.blocks.convolutions.Convolution(spatial_dims=3, in_channels=channels[-1], out_channels=channels[-1], strides=1, act=None, norm=None)
            self.latentLogVarUnit = monai.networks.blocks.convolutions.Convolution(spatial_dims=3, in_channels=channels[-1], out_channels=channels[-1], strides=1, act=None, norm=None)
            self.latentActNormUnit = monai.networks.blocks.ADN(in_channels=channels[-1], act="PRELU", norm="INSTANCE", norm_dim=3, dropout_dim=1)
            
        # Step 3 - Build decoder
        self.decoderUpsampleList = torch.nn.ModuleList()
        self.decoderZUpsampleList = torch.nn.ModuleList()
        self.decoderBlockList    = torch.nn.ModuleList()
        for channelID, channelCount in enumerate(channels[::-1]):

            # Step 2.0 - Init
            if channelID < len(channels) - 1: outChannelThis = channels[::-1][channelID+1]
            else                            : outChannelThis = outChannel
            
            if self.verbose:
                print (' - channelID: ', channelID, ' || channelCountIn(Up): ', channelCount, ' || channelCountOut(Up): ', outChannelThis)

            # Step 2.1 - Upsampling
            if channelID < len(channels) - 1:
                upsampleUnit = monai.networks.blocks.convolutions.Convolution(spatial_dims=3, in_channels=channelCount, out_channels=outChannelThis, strides=2, is_transposed=True)
            else:
                upsampleUnit = monai.networks.blocks.convolutions.Convolution(spatial_dims=3, in_channels=channelCount, out_channels=outChannelThis)
            self.decoderUpsampleList.append(upsampleUnit)

            #Step 2.1.1 - for zUpSampling
            if self.useZSkip:
                if channelID >= 1 and channelID < len(channels) - 1:
                    strideValueForZ = 2**(channelID+1)
                    # outChannelForZSkip = channels[::-1][channelID]
                    zUpsampleUnit   = monai.networks.blocks.convolutions.Convolution(spatial_dims=3, in_channels=channels[-1], out_channels=outChannelThis, strides=strideValueForZ
                                                                                     , is_transposed=True)
                                                                                    # , act=None, norm=None)
                    self.decoderZUpsampleList.append(zUpsampleUnit)        
            
            # Step 2.2 - Convolution
            if useSkipConnections:
                if channelID < len(channels) - 1: inChannelConv = outChannelThis*2  
                else                            : inChannelConv = outChannelThis
            else:
                inChannelConv = outChannelThis
            if self.verbose: print (' - inChannelConv: ', inChannelConv, ' --> ', outChannelThis)
            if channelID < len(channels) - 1:
                convUnit = monai.networks.blocks.convolutions.ResidualUnit(spatial_dims=3, in_channels=inChannelConv, out_channels=outChannelThis, dropout=0.1)
            else:
                convUnit = monai.networks.blocks.convolutions.Convolution(spatial_dims=3, in_channels=inChannelConv, out_channels=outChannelThis, norm=None, act=None)
            self.decoderBlockList.append(convUnit)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        zPreNorm = mu + eps*std
        return zPreNorm

    def forward(self, x):

        try:
            # Step 1 - Encoder
            if self.verbose: print (' - x: ', x.shape)
            xEncoder = x
            xEncoderOutputs = []
            for encoderBlockId, encoderBlock in enumerate(self.encoderBlockList):
                xEncoder     = encoderBlock(xEncoder)
                if self.useSkipConnections:
                    xEncoderOutputs.append(self.zOutput)
                xEncoderDown = self.encoderBlockDownSampleList[encoderBlockId](xEncoder)
                if self.verbose: print (' - xEncoder: ', xEncoder.shape, ' || xEncoderDown: ', xEncoderDown.shape)
                xEncoder     = xEncoderDown
            
            # Step 2 - Variational Latent Space
            if self.variationalLatent:
                zMean    = self.latentMeanUnit(xEncoder)
                zLogVar  = self.latentLogVarUnit(xEncoder)
                zPreNorm = self.reparameterize(zMean, zLogVar)
                xEncoder = self.latentActNormUnit(zPreNorm)
                if self.verbose: print (' - zMean: ', zMean.shape, ' || zLogVar: ', zLogVar.shape, ' || zPreNorm: ', zPreNorm.shape)
            
            # Step 3 -ZSkipping
            if self.useZSkip:
                zUpsampleOutputs=[]
                for zUpsampleBlockId, zUpsampleBlock in enumerate(self.decoderZUpsampleList):
                    zUpSampledTensor = zUpsampleBlock(xEncoder)
                    if self.verbose: print (' - zUpSampledTensor: ', zUpSampledTensor.shape)
                    zUpsampleOutputs.append(zUpSampledTensor)

            # Step 4 - Decoder
            if self.verbose: print ('')
            xDecoder = xEncoder
            for decoderBlockId, decoderBlock in enumerate(self.decoderBlockList):
                
                # Step 4.1 - Do upsampling
                xDecoderUp = self.decoderUpsampleList[decoderBlockId](xDecoder) 
                if self.verbose: print (' - xDecoderUp: ', xDecoderUp.shape)

                if self.useSkipConnections:
                    if self.useZSkip:
                        zUpsampleDecoderUP = self.decoderZUpsampleList[decoderBlockId](xDecoderUp)
                        if self.verbose: print (' - zUpsampleDecoderUP: ', zUpsampleDecoderUP.shape)    
                        #add the residual zUpsampleOutputs to each of the decoder blocks greater than 1
                        if decoderBlockId >1:
                            xDecoderCat = torch.cat([zUpsampleDecoderUP, xDecoderUp], dim=1)
                        else:
                            xDecoderCat = xDecoderUp
                        if self.verbose: print (' - xDecoderCat: ', xDecoderCat.shape)
                        xDecoder = decoderBlock(xDecoderCat)
                        if self.verbose: print (' - xDecoderUp: ', xDecoderUp.shape, ' || xDecoderCat: ', xDecoderCat.shape, ' || xDecoder: ', xDecoder.shape)
                            
                    else:
                        if decoderBlockId < len(self.decoderBlockList) - 1:
                            #xDecoderCat = torch.cat([xEncoderOutputs[-2-decoderBlockId], xDecoderUp], dim=1)
                            xDecoderCat = torch.cat([torch.from_numpy(self.zOutput).to(xDecoderUp.device), xDecoderUp], dim=1)
                        else:
                            xDecoderCat = xDecoderUp
                        if self.verbose: print (' - xDecoderCat: ', xDecoderCat.shape)
                        xDecoder = decoderBlock(xDecoderCat)
                        if self.verbose: print (' - xDecoderUp: ', xDecoderUp.shape, ' || xDecoderCat: ', xDecoderCat.shape, ' || xDecoder: ', xDecoder.shape)

                            
                else:
                    if self.useZSkip:
                        if decoderBlockId >= 1 and decoderBlockId < len(self.decoderBlockList) - 1:  
                            #either add or cat
                            if 1:
                                xDecoderUp = torch.add(zUpsampleOutputs[decoderBlockId-1], xDecoderUp)
                            if 0:
                                xDecoderUp = torch.cat()

                            
                        else:
                            xDecoderUp = xDecoderUp
                    
                    xDecoder = decoderBlock(xDecoderUp)
                    if self.verbose: print (' - xDecoderUp: ', xDecoderUp.shape, ' || xDecoder: ', xDecoder.shape)
                
            # Step 3 - Return
            if self.variationalLatent:
                if self.returnLatent:
                    return zMean, zLogVar, zPreNorm, xDecoder # during inference
                elif not self.returnLatent:
                    return zMean, zLogVar, xDecoder # during training
            else:
                if self.returnLatent:
                    return xEncoder, xDecoder
                else:
                    return xDecoder

        except:
            traceback.print_exc()
            pdb.set_trace()
            return None, None


if __name__ == "__main__":

    try:

        # myUNetSeg
        if 0:
            channels = [16, 32, 64, 128, 256] # receptive field = [(3,5,10), (12, 14, 28), (30, 32, 64), (66, 68, 136), (138, 140, 280)], params = 7.148M (for skipConnections=True)
            # channels = [4, 8, 16, 32, 64]
            model = myZSKIPAENet(inChannel=1, outChannel=3, channels=channels, useSkipConnections=True, returnLatent=True, verbose=True, useZSkip=True)
            model = model.cuda()
            
            X = torch.randn(2, 1, 96, 96, 96).cuda()
            z, Y = model(X)
            print ('\n - Y: ', Y.shape, ' || z: ', z.shape)
            pdb.set_trace()
            
            print (torchsummary.summary(model, (1, 96, 96, 96)))
            torch.onnx.export(model, torch.randn(1, 1, 96, 96, 96).cuda(), 'myUnet.onnx', verbose=True, input_names=['input'], output_names=['output']) # pip install onnx
            import onnx
            onnx.save(onnx.shape_inference.infer_shapes(onnx.load('myUnet.onnx')), 'myUnet.onnx')

        # myAESeg
        elif 0:
            X = torch.randn(2, 1, 96, 96, 96).cuda()
            channels = [16, 32, 64, 128, 256] # receptive field = [(3,5,10), (12, 14, 28), (30, 32, 64), (66, 68, 136), (138, 140, 280)], params = 7.148M (for skipConnections=True)
            
            model = myZSKIPAENet(inChannel=1, outChannel=3, channels=channels, useSkipConnections=False, returnLatent=False, verbose=True, useZSkip=False)
            model = model.cuda()
            # z, Y = model(X)
            # print ('\n - Y: ', Y.shape, ' || z: ', z.shape)
            Y = model(X)
            print ('\n - Y: ', Y.shape)
            
            onnxName = 'myAESeg.onnx'
        
        # myAE (variational + skipVAE) - for PET Recon
        elif 1:
            X = torch.randn(2, 1, 96, 96, 96).cuda()
            channels = [16, 32, 64, 128, 256] # receptive field = [(3,5,10), (12, 14, 28), (30, 32, 64), (66, 68, 136), (138, 140, 280)], params = 7.148M (for skipConnections=True)
            model = MyAutoEncoder(inChannel=1, outChannel=1, channels=channels
                                  , useSkipConnections=False, returnLatent=False, variationalLatent=True, useZSkip=True
                                  , verbose=True)
            model = model.cuda()            
            zMean, zLogVar, Y = model(X)
            print ('\n - Y: ', Y.shape, ' || zMean: ', zMean.shape, ' || zLogVar: ', zLogVar.shape)

            onnxName = 'zSKIPAENet-v2.onnx'

        ########## Save as .onnx
        if 1:
            print (torchsummary.summary(model, (1, 96, 96, 96)))
            torch.onnx.export(model, torch.randn(1, 1, 96, 96, 96).cuda(), onnxName, verbose=True, input_names=['input'], output_names=['output']) # pip install onnx
            import onnx
            onnx.save(onnx.shape_inference.infer_shapes(onnx.load(onnxName)), onnxName)

    except:
        traceback.print_exc()
        pdb.set_trace()